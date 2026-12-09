#include "functions/ducklake_sort_layout.hpp"

#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/create_sort_key.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "storage/ducklake_metadata_info.hpp"
#include "storage/ducklake_metadata_manager.hpp"
#include "storage/ducklake_sort_data.hpp"
#include "storage/ducklake_stats.hpp"
#include "storage/ducklake_table_entry.hpp"

#include <algorithm>

namespace duckdb {

//! Whether the minimum and maximum that the statistics of a file hold for a column of this type are in the order a
//! sort puts its values in
static bool HasComparableFileBounds(const LogicalType &type) {
	switch (type.id()) {
	// a key sorts strings in binary order, whatever the default collation, as their statistics are
	case LogicalTypeId::VARCHAR:
	// the text of a UUID sorts like its value
	case LogicalTypeId::UUID:
		return true;
	// the Parquet writer stores these as DOUBLE, and the file statistics hold no minimum and maximum of them
	case LogicalTypeId::HUGEINT:
	case LogicalTypeId::UHUGEINT:
	case LogicalTypeId::TIME_TZ:
		return false;
	default:
		return RequiresValueComparison(type);
	}
}

//! Whether the key of a file lies between the transform of the minimum and of the maximum of its column
static bool KeepsOrderOfValues(DuckLakeTransformType transform_type) {
	switch (transform_type) {
	case DuckLakeTransformType::IDENTITY:
	case DuckLakeTransformType::YEAR:
	case DuckLakeTransformType::EPOCH_YEAR:
	case DuckLakeTransformType::EPOCH_MONTH:
	case DuckLakeTransformType::EPOCH_DAY:
	case DuckLakeTransformType::EPOCH_HOUR:
		return true;
	default:
		return false;
	}
}

vector<DuckLakeSortPrefixKey> GetSortKeyPrefix(DuckLakeTableEntry &table) {
	vector<DuckLakeSortPrefixKey> prefix;
	auto sort_data = table.GetSortData();
	if (!sort_data || !sort_data->IsStable()) {
		return prefix;
	}
	for (auto &field : sort_data->fields) {
		auto &key = *field.key;
		auto &column_type = table.GetFieldData().GetByFieldIndex(key.field_id)->Type();
		if (!HasComparableFileBounds(column_type) || !KeepsOrderOfValues(key.transform.type)) {
			break;
		}
		prefix.push_back({key, column_type,
		                  DuckLakePartitionUtils::GetPartitionKeyType(key.transform.type, column_type),
		                  OrderModifiers(field.sort_direction, field.null_order)});
	}
	return prefix;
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

static DuckLakeFileKeyRange BuildFileKeyRange(ClientContext &context, const vector<DuckLakeSortPrefixKey> &prefix,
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
			partition_ranges.emplace(entry.first, retyped ? DuckLakeFileKeyRange()
			                                              : BuildFileKeyRange(context, sort_prefix, entry.second));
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

} // namespace duckdb
