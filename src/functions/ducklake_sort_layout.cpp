#include "functions/ducklake_sort_layout.hpp"

#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/create_sort_key.hpp"
#include "duckdb/parser/expression/columnref_expression.hpp"
#include "duckdb/parser/expression/function_expression.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "storage/ducklake_metadata_info.hpp"
#include "storage/ducklake_metadata_manager.hpp"
#include "storage/ducklake_sort_data.hpp"
#include "storage/ducklake_stats.hpp"
#include "storage/ducklake_table_entry.hpp"

#include <algorithm>

namespace duckdb {

//! Why the minimum and maximum in the file statistics of a column do not bound its values in the order a sort puts them
//! in, empty when they do
static string GetFileBoundsError(const DuckLakeFieldId &column) {
	auto &type = column.Type();
	switch (type.id()) {
	// a key sorts strings in binary order, whatever the default collation, as their statistics are
	case LogicalTypeId::VARCHAR:
	// the text of a UUID sorts like its value
	case LogicalTypeId::UUID:
		return string();
	// The Parquet writer stores a HUGEINT or UHUGEINT as DOUBLE, and the file statistics hold no minimum and maximum of
	// them. The statistics of a nested column are per field.
	case LogicalTypeId::HUGEINT:
	case LogicalTypeId::UHUGEINT:
	case LogicalTypeId::LIST:
	case LogicalTypeId::MAP:
		return StringUtil::Format("the file statistics hold no minimum and maximum of column %s of type %s",
		                          SQLIdentifier(column.Name()), type);
	case LogicalTypeId::TIME_TZ:
		break;
	default:
		if (RequiresValueComparison(type)) {
			return string();
		}
	}
	return StringUtil::Format(
	    "the minimum and maximum in the file statistics of column %s of type %s are not in sort order",
	    SQLIdentifier(column.Name()), type);
}

//! Why the key of a file does not lie between the keys of the minimum and the maximum of its column, empty when it does
static string GetPrefixKeyError(DuckLakeTableEntry &table, const DuckLakeSortFieldInfo &field) {
	auto &key = *field.key;
	auto &column = *table.GetFieldData().GetByFieldIndex(key.field_id);
	string epoch_transform;
	switch (key.transform.type) {
	case DuckLakeTransformType::MONTH:
		epoch_transform = "epoch_month";
		break;
	case DuckLakeTransformType::DAY:
		epoch_transform = "epoch_day";
		break;
	case DuckLakeTransformType::HOUR:
		epoch_transform = "epoch_hour";
		break;
	default:
		return GetFileBoundsError(column);
	}
	return StringUtil::Format("`%s` does not keep the order of its column; use `%s(%s)`", field.expression,
	                          epoch_transform, SQLIdentifier(column.Name()));
}

vector<DuckLakeSortPrefixKey> GetSortKeyPrefix(DuckLakeTableEntry &table) {
	vector<DuckLakeSortPrefixKey> prefix;
	auto sort_data = table.GetSortData();
	if (!sort_data || !sort_data->IsStable()) {
		return prefix;
	}
	for (auto &field : sort_data->fields) {
		if (!GetPrefixKeyError(table, field).empty()) {
			break;
		}
		auto &key = *field.key;
		auto &column_type = table.GetFieldData().GetByFieldIndex(key.field_id)->Type();
		prefix.push_back({key, column_type,
		                  DuckLakePartitionUtils::GetPartitionKeyType(key.transform.type, column_type),
		                  OrderModifiers(field.sort_direction, field.null_order)});
	}
	return prefix;
}

//! The column of the table that an expression references by itself, if it is one
static optional_ptr<const ColumnDefinition> GetColumnReference(DuckLakeTableEntry &table,
                                                               const ParsedExpression &expression) {
	if (expression.GetExpressionClass() != ExpressionClass::COLUMN_REF) {
		return nullptr;
	}
	auto &name = expression.Cast<ColumnRefExpression>().GetColumnName();
	if (!table.GetColumns().ColumnExists(name)) {
		return nullptr;
	}
	return &table.GetColumns().GetColumn(name);
}

//! Why a sort field that is not a key cannot be one, with the key to use instead where one orders rows the same
static string GetNotAKeyError(DuckLakeTableEntry &table, const DuckLakeSortFieldInfo &field) {
	if (!IsDuckDBDialect(field.dialect)) {
		return StringUtil::Format("`%s` is an expression of the %s dialect, not a sort key", field.expression,
		                          field.dialect);
	}
	auto expression = std::move(Parser::GetBuiltinParser().ParseExpressionList(field.expression)[0]);
	auto column = GetColumnReference(table, *expression);
	if (column) {
		auto &type = column->Type();
		if (type.id() == LogicalTypeId::LIST || type.id() == LogicalTypeId::MAP) {
			// the migration to 2.0 leaves a list or map column an expression, as it does not read its elements
			auto &field_id = table.GetFieldData().GetByRootIndex(PhysicalIndex(column->StorageOid()));
			auto key = DuckLakeTableEntry::GetSortKey(
			    nullptr, *expression, [&](const Identifier &) -> optional<pair<FieldIndex, LogicalType>> {
				    return make_pair(field_id.GetFieldIndex(), type);
			    });
			if (key) {
				return StringUtil::Format("column %s of type %s is not recorded as a sort key; run ALTER TABLE ... SET "
				                          "SORTED BY again to make it one",
				                          SQLIdentifier(column->Name()), type);
			}
		}
		return StringUtil::Format("column %s of type %s cannot be a sort key", SQLIdentifier(column->Name()), type);
	}
	auto error = StringUtil::Format("`%s` is an SQL expression, not a sort key", field.expression);
	if (expression->GetExpressionClass() != ExpressionClass::FUNCTION) {
		return error;
	}
	auto &function = expression->Cast<FunctionExpression>();
	auto &arguments = function.GetArguments();
	if (StringUtil::Lower(function.FunctionName().GetIdentifierName()) != "date_trunc" || arguments.size() != 2 ||
	    arguments[0].GetExpression().GetExpressionClass() != ExpressionClass::CONSTANT) {
		return error;
	}
	column = GetColumnReference(table, arguments[1].GetExpression());
	if (!column || (column->Type().id() != LogicalTypeId::DATE && !LogicalType::TypeIsTimestamp(column->Type()))) {
		return error;
	}
	auto part = StringUtil::Lower(arguments[0].GetExpression().ToString());
	for (string unit : {"year", "month", "day", "hour"}) {
		if (part != "'" + unit + "'") {
			continue;
		}
		auto sort_key = StringUtil::Format("epoch_%s(%s)", unit, SQLIdentifier(column->Name()));
		if (column->Type().id() == LogicalTypeId::TIMESTAMP_TZ) {
			return StringUtil::Format("%s; `%s` is a sort key, but it truncates in UTC, while date_trunc truncates a "
			                          "TIMESTAMP WITH TIME ZONE in the session time zone",
			                          error, sort_key);
		}
		return StringUtil::Format("%s; use `%s`", error, sort_key);
	}
	return error;
}

string GetSortKeyPrefixError(DuckLakeTableEntry &table) {
	auto sort_data = table.GetSortData();
	if (!sort_data || sort_data->fields.empty()) {
		return "it has no sort order; set one with ALTER TABLE ... SET SORTED BY";
	}
	for (auto &field : sort_data->fields) {
		if (!field.key) {
			return GetNotAKeyError(table, field);
		}
	}
	return GetPrefixKeyError(table, sort_data->fields[0]);
}

//! The key of a row whose column holds value
static Value GetKeyValue(ClientContext &context, const DuckLakeSortPrefixKey &key, Value value) {
	auto expr = DuckLakePartitionUtils::ApplyPartitionTransform(
	    context, make_uniq<BoundConstantExpression>(std::move(value)), key.key);
	return ExpressionExecutor::EvaluateScalar(context, *expr);
}

//! Compares in sort order
static int CompareBounds(const Value &left, const Value &right, const OrderModifiers &order) {
	bool left_null = left.IsNull();
	bool right_null = right.IsNull();
	if (left_null || right_null) {
		if (left_null && right_null) {
			return 0;
		}
		bool nulls_first = order.null_type == OrderByNullType::NULLS_FIRST;
		return left_null == nulls_first ? -1 : 1;
	}
	auto comparison = left < right ? -1 : (left == right ? 0 : 1);
	return order.order_type == OrderType::DESCENDING ? -comparison : comparison;
}

//! Compares in sort order up to the shorter tuple, 0 when that part is equal
static int CompareBoundTuples(const vector<Value> &left, const vector<Value> &right,
                              const vector<DuckLakeSortPrefixKey> &prefix) {
	auto depth = MinValue(left.size(), right.size());
	D_ASSERT(depth <= prefix.size());
	for (idx_t i = 0; i < depth; i++) {
		auto comparison = CompareBounds(left[i], right[i], prefix[i].order);
		if (comparison != 0) {
			return comparison;
		}
	}
	return 0;
}

//! A total order of lower bounds: a tuple that ends early bounds all later keys from below, so it sorts first
static int CompareLowerBounds(const vector<Value> &left, const vector<Value> &right,
                              const vector<DuckLakeSortPrefixKey> &prefix) {
	auto comparison = CompareBoundTuples(left, right, prefix);
	if (comparison != 0 || left.size() == right.size()) {
		return comparison;
	}
	return left.size() < right.size() ? -1 : 1;
}

//! A total order of upper bounds: a tuple that ends early bounds all later keys from above, so it sorts last
static int CompareUpperBounds(const vector<Value> &left, const vector<Value> &right,
                              const vector<DuckLakeSortPrefixKey> &prefix) {
	auto comparison = CompareBoundTuples(left, right, prefix);
	if (comparison != 0 || left.size() == right.size()) {
		return comparison;
	}
	return left.size() < right.size() ? 1 : -1;
}

DuckLakeFileKeyRange BuildFileKeyRange(ClientContext &context, const vector<DuckLakeSortPrefixKey> &prefix,
                                       const vector<DuckLakeFileKeyStats> &stats) {
	D_ASSERT(prefix.size() == stats.size());
	DuckLakeFileKeyRange range;
	for (idx_t i = 0; i < prefix.size(); i++) {
		auto &key = prefix[i];
		auto &key_stats = stats[i];
		if (!key_stats.has_stats) {
			break;
		}
		if (!key_stats.has_min_max) {
			// value_count counts the values that are not NULL
			if (key_stats.null_count == 0 || key_stats.value_count > 0) {
				break;
			}
			range.lower.emplace_back(key.type);
			range.upper.emplace_back(key.type);
			continue;
		}
		auto min = key_stats.min;
		auto max = key_stats.max;
		if (!min || !max) {
			break;
		}
		if (key.column_type.IsFloating() && key_stats.can_contain_nan) {
			// NaN sorts after every other value and is not part of the minimum and maximum of a file
			max = Value("nan").DefaultCastAs(key.column_type);
		}
		auto min_key = GetKeyValue(context, key, std::move(*min));
		auto max_key = GetKeyValue(context, key, std::move(*max));
		// the transform of an infinite timestamp is NULL, which the column statistics do not count
		if (min_key.IsNull() || max_key.IsNull()) {
			break;
		}
		// A string truncated in the statistics still bounds the values of the file, as the writer rounds a truncated
		// maximum up, but equal truncated bounds do not make them a single value
		bool truncated =
		    key.column_type.id() == LogicalTypeId::VARCHAR && (!key_stats.min_is_exact || !key_stats.max_is_exact);
		bool is_constant = key_stats.null_count == 0 && !truncated && min_key == max_key;

		bool descending = key.order.order_type == OrderType::DESCENDING;
		auto first = descending ? std::move(max_key) : std::move(min_key);
		auto last = descending ? std::move(min_key) : std::move(max_key);
		if (key_stats.null_count > 0) {
			auto &null_end = key.order.null_type == OrderByNullType::NULLS_FIRST ? first : last;
			null_end = Value(key.type);
		}
		range.lower.push_back(std::move(first));
		range.upper.push_back(std::move(last));
		if (!is_constant) {
			break;
		}
	}
	D_ASSERT(range.lower.size() == range.upper.size());
	return range;
}

map<DataFileIndex, file_key_ranges_t>
GetPartitionKeyRanges(ClientContext &context, DuckLakeMetadataManager &metadata_manager, DuckLakeTableEntry &table,
                      const vector<DuckLakeSortPrefixKey> &sort_prefix, const set<DataFileIndex> &partition_files) {
	vector<FieldIndex> column_ids;
	vector<LogicalType> column_types;
	for (auto &key : sort_prefix) {
		column_ids.push_back(key.key.field_id);
		column_types.push_back(key.column_type);
	}
	// A column retyped in this transaction keeps the statistics written under its old type until commit, which need not
	// bound its values in the new type: a FLOAT 1.3 is 1.2999999523... as a DOUBLE. The files then have no bounds.
	bool retyped = table.ChangedColumnType();
	map<DataFileIndex, file_key_ranges_t> ranges;
	for (auto &partition :
	     metadata_manager.GetPartitionFileKeyStats(table.GetTableId(), column_ids, column_types, partition_files)) {
		auto &partition_ranges = ranges[partition.first];
		for (auto &entry : partition.second) {
			auto range =
			    retyped ? DuckLakeFileKeyRange() : BuildFileKeyRange(context, sort_prefix, entry.second.key_stats);
			range.sort_id = entry.second.sort_id;
			range.write_id = entry.second.write_id;
			partition_ranges.emplace(entry.first, std::move(range));
		}
	}
	return ranges;
}

//! Whether adding a file to a pack would move the pack away from the target file size
static bool MovesAwayFromTarget(idx_t pack_size, idx_t file_size, idx_t target_file_size) {
	const int64_t current_size_diff = NumericCast<int64_t>(pack_size) - target_file_size;
	const int64_t merged_size_diff = NumericCast<int64_t>(pack_size + file_size) - target_file_size;
	return pack_size > 0 && std::abs(merged_size_diff) >= std::abs(current_size_diff);
}

vector<vector<idx_t>> PackToTargetSize(const vector<DuckLakeMergeFile> &files, const vector<idx_t> &run,
                                       idx_t target_file_size) {
	vector<vector<idx_t>> packs;
	idx_t pack_size = 0;
	for (auto file_idx : run) {
		auto file_size = files[file_idx].size;
		if (packs.empty() || MovesAwayFromTarget(pack_size, file_size, target_file_size)) {
			packs.emplace_back();
			pack_size = 0;
		}
		packs.back().push_back(file_idx);
		pack_size += file_size;
	}
	return packs;
}

//! Orders key ranges by lower bound, and ranges with equal lower bounds by upper bound
static int CompareKeyRanges(const DuckLakeFileKeyRange &left, const DuckLakeFileKeyRange &right,
                            const vector<DuckLakeSortPrefixKey> &prefix) {
	auto comparison = CompareLowerBounds(left.lower, right.lower, prefix);
	if (comparison != 0) {
		return comparison;
	}
	return CompareUpperBounds(left.upper, right.upper, prefix);
}

using key_range_ref_t = reference<const DuckLakeFileKeyRange>;

namespace {
//! The live files of a partition that a merge leaves as they are, which no merged file may grow over
class UntouchedFiles {
public:
	UntouchedFiles(const file_key_ranges_t &live_ranges, const set<DataFileIndex> &merged,
	               const vector<DuckLakeSortPrefixKey> &prefix)
	    : prefix(prefix) {
		for (auto &entry : live_ranges) {
			if (!entry.second.lower.empty() && !merged.count(entry.first)) {
				ranges.push_back(entry.second);
			}
		}
		std::stable_sort(ranges.begin(), ranges.end(), [&](key_range_ref_t left, key_range_ref_t right) {
			return CompareLowerBounds(left.get().lower, right.get().lower, prefix) < 0;
		});
		for (auto &range : ranges) {
			bool larger = largest_upper.empty() ||
			              CompareUpperBounds(range.get().upper, largest_upper.back().get().upper, prefix) > 0;
			largest_upper.push_back(larger ? range : largest_upper.back());
		}
	}

	//! Whether an untouched file lies between files that end at upper and files that start at lower: they share no
	//! key, as lower sorts after upper up to the shorter tuple, and an untouched file that starts before lower reaches
	//! past upper. Both orders of bounds are total: a tuple that ends early sorts as if its missing keys were the
	//! lowest (lower bound) or the highest (upper bound) value, so it counts as reaching furthest. The untouched files
	//! that start before lower are therefore a prefix of their order, and one of them reaches past upper exactly when
	//! the largest of their upper bounds does.
	bool LieBetween(const vector<Value> &upper, const vector<Value> &lower) const {
		if (CompareBoundTuples(upper, lower, prefix) >= 0) {
			return false;
		}
		auto starts_before = std::partition_point(ranges.begin(), ranges.end(), [&](key_range_ref_t range) {
			return CompareLowerBounds(range.get().lower, lower, prefix) < 0;
		});
		if (starts_before == ranges.begin()) {
			return false;
		}
		auto &reach = largest_upper[NumericCast<idx_t>(starts_before - ranges.begin()) - 1].get().upper;
		return CompareUpperBounds(reach, upper, prefix) > 0;
	}

private:
	const vector<DuckLakeSortPrefixKey> &prefix;
	//! By lower bound
	vector<key_range_ref_t> ranges;
	//! The range with the largest upper bound of the ranges up to each
	vector<key_range_ref_t> largest_upper;
};
} // namespace

vector<DuckLakeMergePack> PlanMergePacks(const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                         const vector<DuckLakeMergeFile> &files,
                                         const vector<DuckLakeMergeGroup> &groups,
                                         const vector<file_key_ranges_t> &partition_ranges, idx_t target_file_size) {
	vector<DuckLakeMergePack> packs;
	for (auto &group : groups) {
		if (group.files.size() < 2) {
			continue;
		}
		auto &live_ranges = partition_ranges[group.partition];
		set<DataFileIndex> group_ids;
		vector<idx_t> unbounded;
		vector<pair<idx_t, key_range_ref_t>> bounded;
		for (auto file_idx : group.files) {
			auto &file_id = files[file_idx].id;
			group_ids.insert(file_id);
			// a candidate that a concurrent commit removed after the candidates were read has no range
			auto range = live_ranges.find(file_id);
			if (range == live_ranges.end() || range->second.lower.empty()) {
				unbounded.push_back(file_idx);
			} else {
				bounded.emplace_back(file_idx, range->second);
			}
		}
		// files that can hold any key overlap every file already, so merging them with each other grows over nothing
		for (auto &pack : PackToTargetSize(files, unbounded, target_file_size)) {
			packs.push_back({std::move(pack), group.bind_to_latest});
		}
		// files of other groups count as untouched, merged in this call or not: no file of this group grows over them
		UntouchedFiles untouched(live_ranges, group_ids, sort_prefix);
		std::stable_sort(bounded.begin(), bounded.end(),
		                 [&](const pair<idx_t, key_range_ref_t> &left, const pair<idx_t, key_range_ref_t> &right) {
			                 return CompareKeyRanges(left.second, right.second, sort_prefix) < 0;
		                 });

		// The candidates are added to a pack in the order of their lower bounds. A candidate starts a new pack when an
		// untouched file lies between the pack and it.
		optional_ptr<const vector<Value>> pack_upper;
		idx_t pack_size = 0;
		for (auto &candidate : bounded) {
			auto &range = candidate.second.get();
			auto file_size = files[candidate.first].size;
			if (!pack_upper || MovesAwayFromTarget(pack_size, file_size, target_file_size) ||
			    untouched.LieBetween(*pack_upper, range.lower)) {
				packs.push_back({{}, group.bind_to_latest});
				pack_upper = range.upper;
				pack_size = 0;
			} else if (CompareUpperBounds(range.upper, *pack_upper, sort_prefix) > 0) {
				pack_upper = range.upper;
			}
			packs.back().files.push_back(candidate.first);
			pack_size += file_size;
		}
	}
	return packs;
}

//! Narrows the bounds of the rows of several files to the bounds that every file written by a sort of these rows lies
//! within: a file that holds different values of a key holds any values of the keys after it
static void CoarsenBounds(vector<Value> &lower, vector<Value> &upper, const vector<DuckLakeSortPrefixKey> &prefix) {
	auto depth = MinValue(lower.size(), upper.size());
	idx_t equal_keys = 0;
	while (equal_keys < depth && CompareBounds(lower[equal_keys], upper[equal_keys], prefix[equal_keys].order) == 0) {
		equal_keys++;
	}
	auto size = equal_keys < depth ? equal_keys + 1 : depth;
	lower.resize(size);
	upper.resize(size);
}

namespace {
//! Candidate files that are adjacent in the order of their lower bounds: a sorted file that is kept as it is, or files
//! that one copy sorts into new files
struct GlobalSortBlock {
	//! The positions of the files in the order of their lower bounds
	idx_t begin;
	idx_t end;
	bool keep;
	//! Whether the block is a kept file of the target size, which keeps the files on either side of it apart
	bool separates;
	//! The write of a kept file, and unset for files that are sorted: blocks of one write are kept files of one sorted
	//! copy
	optional_idx write_id;
	//! The key range of a kept file. Of sorted files, the range that every file the sort writes lies within: from the
	//! lowest lower bound to the highest upper bound of the files, ending after the first key that differs between the
	//! two, as a written file can hold several of its values
	vector<Value> lower;
	vector<Value> upper;
	//! The highest upper bound of this block and all blocks before it
	vector<Value> upper_so_far;
};
} // namespace

vector<vector<idx_t>> PlanGlobalSort(const vector<DuckLakeSortPrefixKey> &sort_prefix, bool full_ties, idx_t sort_id,
                                     const vector<DuckLakeMergeFile> &files, const vector<idx_t> &group,
                                     const file_key_ranges_t &live_ranges, const set<DataFileIndex> &candidates,
                                     idx_t target_file_size) {
	// a candidate that a concurrent commit removed after the candidates were read has no range
	const DuckLakeFileKeyRange removed_file;
	vector<pair<idx_t, key_range_ref_t>> order;
	for (auto file_idx : group) {
		auto range = live_ranges.find(files[file_idx].id);
		order.emplace_back(file_idx, range == live_ranges.end() ? removed_file : range->second);
	}
	auto separates = [&](idx_t file_idx, const DuckLakeFileKeyRange &range) {
		return range.sort_id == sort_id && files[file_idx].size >= target_file_size;
	};
	// Of files with equal bounds, which a sort can write in any order, the files that are merged with their neighbours
	// come first. A kept file then never sits between a small file and the files a sort writes next to it, which
	// would keep them apart in this call but not in the next.
	std::stable_sort(order.begin(), order.end(),
	                 [&](const pair<idx_t, key_range_ref_t> &left, const pair<idx_t, key_range_ref_t> &right) {
		                 auto comparison = CompareKeyRanges(left.second, right.second, sort_prefix);
		                 if (comparison == 0) {
			                 return !separates(left.first, left.second) && separates(right.first, right.second);
		                 }
		                 return comparison < 0;
	                 });
	// Unlike for a plain merge, a file of another group that this call rewrites is not untouched: the next call sees
	// the files it is rewritten into, which can leave the gap it covered, so it would merge what this call keeps apart.
	UntouchedFiles untouched(live_ranges, candidates, sort_prefix);

	// Rows of two files are in sort order when the upper bound of one sorts before the lower bound of the other. Equal
	// bounds that end early, or that hold all prefix keys while the sort has more, leave the order of the rows open.
	auto apart = [&](const vector<Value> &upper, const vector<Value> &lower) {
		auto comparison = CompareBoundTuples(upper, lower, sort_prefix);
		return comparison < 0 || (comparison == 0 && full_ties && upper.size() == sort_prefix.size() &&
		                          lower.size() == sort_prefix.size());
	};
	// two kept files of one sorted copy are in sort order whatever their bounds leave open
	auto conflict = [&](const GlobalSortBlock &left, const GlobalSortBlock &right) {
		if (left.write_id.IsValid() && left.write_id == right.write_id) {
			return false;
		}
		return !apart(left.upper, right.lower) && !apart(right.upper, left.lower);
	};

	// The blocks are built in the order of the lower bounds of their files, and each block conflicts with no block
	// before it. A new file is a block of its own. It is merged with the earliest block it conflicts with and all
	// blocks after that one, and with the last block when neither is a separating file and no untouched file lies
	// between them, so that no small file is left next to another small file or next to the last file a sort writes.
	// The merged block is sorted by one copy, and the range that its files will have can conflict with more blocks.
	// A block cannot conflict with a block whose lower bound sorts after the highest upper bound up to it.
	vector<GlobalSortBlock> blocks;
	for (idx_t pos = 0; pos < order.size(); pos++) {
		auto &range = order[pos].second.get();
		GlobalSortBlock block;
		block.begin = pos;
		block.end = pos + 1;
		block.keep = range.sort_id == sort_id;
		block.separates = separates(order[pos].first, range);
		block.write_id = block.keep ? range.write_id : optional_idx();
		block.lower = range.lower;
		block.upper = range.upper;
		while (true) {
			optional_idx merge_from;
			for (idx_t i = blocks.size(); i > 0 && !apart(blocks[i - 1].upper_so_far, block.lower); i--) {
				if (conflict(blocks[i - 1], block)) {
					merge_from = i - 1;
				}
			}
			if (!merge_from.IsValid() && !blocks.empty() && !blocks.back().separates && !block.separates &&
			    !untouched.LieBetween(blocks.back().upper, block.lower)) {
				merge_from = blocks.size() - 1;
			}
			if (!merge_from.IsValid()) {
				break;
			}
			for (idx_t i = merge_from.GetIndex(); i < blocks.size(); i++) {
				if (CompareUpperBounds(blocks[i].upper, block.upper, sort_prefix) > 0) {
					block.upper = blocks[i].upper;
				}
			}
			block.begin = blocks[merge_from.GetIndex()].begin;
			block.keep = false;
			block.separates = false;
			block.write_id = optional_idx();
			block.lower = order[block.begin].second.get().lower;
			CoarsenBounds(block.lower, block.upper, sort_prefix);
			blocks.resize(merge_from.GetIndex());
		}
		block.upper_so_far = block.upper;
		if (!blocks.empty() && CompareUpperBounds(blocks.back().upper_so_far, block.upper_so_far, sort_prefix) > 0) {
			block.upper_so_far = blocks.back().upper_so_far;
		}
		blocks.push_back(std::move(block));
	}
	vector<vector<idx_t>> sorts;
	for (auto &block : blocks) {
		if (block.keep) {
			continue;
		}
		sorts.emplace_back();
		for (idx_t pos = block.begin; pos < block.end; pos++) {
			sorts.back().push_back(order[pos].first);
		}
	}
	return sorts;
}

vector<vector<Value>> ChooseRangeCuts(const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                      const vector<DuckLakeRowGroupBounds> &row_groups, idx_t range_rows) {
	// Cuts are ordered as lower bounds, in the order of the rows at or after them: a cut sorts before a longer cut that
	// starts with its keys. A range between two cuts in this order holds exactly the rows at or after the first and
	// before the second.
	auto before = [&](const vector<Value> &left, const vector<Value> &right) {
		return CompareLowerBounds(left, right, sort_prefix) < 0;
	};
	vector<vector<Value>> candidates;
	for (auto &row_group : row_groups) {
		if (!row_group.range.lower.empty()) {
			candidates.push_back(row_group.range.lower);
			candidates.push_back(row_group.range.upper);
		}
	}
	std::sort(candidates.begin(), candidates.end(), before);
	candidates.erase(
	    std::unique(candidates.begin(), candidates.end(),
	                [&](const vector<Value> &left, const vector<Value> &right) { return !before(left, right); }),
	    candidates.end());

	// Stretch i holds the rows before candidate i and at or after the candidate before it. The rows of a row group are
	// spread over the stretches from the one its lower bound starts in to the one its upper bound ends in, added up as
	// the change of the rows per stretch from one stretch to the next.
	vector<double> rows_change(candidates.size() + 2, 0);
	double total_rows = 0;
	for (auto &row_group : row_groups) {
		idx_t first = 0;
		idx_t last = candidates.size();
		if (!row_group.range.lower.empty()) {
			auto &range = row_group.range;
			first = NumericCast<idx_t>(
			    std::partition_point(candidates.begin(), candidates.end(),
			                         [&](const vector<Value> &cut) { return !before(range.lower, cut); }) -
			    candidates.begin());
			last = NumericCast<idx_t>(std::partition_point(candidates.begin(), candidates.end(),
			                                               [&](const vector<Value> &cut) {
				                                               return CompareBoundTuples(range.upper, cut,
				                                                                         sort_prefix) >= 0;
			                                               }) -
			                          candidates.begin());
			last = MaxValue(first, last);
		}
		auto rows = static_cast<double>(row_group.rows);
		total_rows += rows;
		auto rows_per_stretch = rows / static_cast<double>(last - first + 1);
		rows_change[first] += rows_per_stretch;
		rows_change[last + 1] -= rows_per_stretch;
	}

	// A range ends at a candidate when it holds range_rows rows, or when it holds half of them and the next stretch
	// would take it past them
	auto limit = static_cast<double>(range_rows);
	vector<vector<Value>> cuts;
	double stretch_rows = rows_change[0];
	double rows_before = 0;
	double rows_before_cut = 0;
	for (idx_t i = 0; i < candidates.size(); i++) {
		rows_before += stretch_rows;
		stretch_rows += rows_change[i + 1];
		auto range = rows_before - rows_before_cut;
		if (range >= limit || (range >= limit / 2 && range + stretch_rows > limit)) {
			cuts.push_back(std::move(candidates[i]));
			rows_before_cut = rows_before;
		}
	}
	if (!cuts.empty() && total_rows - rows_before_cut < limit / 2) {
		cuts.pop_back();
	}
	return cuts;
}

bool KeyRangeIntersects(const vector<DuckLakeSortPrefixKey> &sort_prefix, const DuckLakeFileKeyRange &range,
                        const vector<Value> &lower, const vector<Value> &upper) {
	// The bounds of the file leave the keys after them open, so every row is before lower only when the upper bound
	// sorts before it in the keys that both hold, and at or after upper only when the lower bound does as a lower bound
	if (!lower.empty() && CompareBoundTuples(range.upper, lower, sort_prefix) < 0) {
		return false;
	}
	return upper.empty() || CompareLowerBounds(range.lower, upper, sort_prefix) < 0;
}

} // namespace duckdb
