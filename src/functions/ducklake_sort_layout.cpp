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
		                  field.sort_direction, field.null_order});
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
                              const vector<OrderModifiers> &orders) {
	auto depth = MinValue(left.size(), right.size());
	D_ASSERT(depth <= orders.size());
	for (idx_t i = 0; i < depth; i++) {
		auto comparison = CompareBounds(left[i], right[i], orders[i]);
		if (comparison != 0) {
			return comparison;
		}
	}
	return 0;
}

//! A total order of lower bounds: a tuple that ends early bounds all later keys from below, so it sorts first
static int CompareLowerBounds(const vector<Value> &left, const vector<Value> &right,
                              const vector<OrderModifiers> &orders) {
	auto comparison = CompareBoundTuples(left, right, orders);
	if (comparison != 0 || left.size() == right.size()) {
		return comparison;
	}
	return left.size() < right.size() ? -1 : 1;
}

//! A total order of upper bounds: a tuple that ends early bounds all later keys from above, so it sorts last
static int CompareUpperBounds(const vector<Value> &left, const vector<Value> &right,
                              const vector<OrderModifiers> &orders) {
	auto comparison = CompareBoundTuples(left, right, orders);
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
		auto min = TryCastStatsBound(key_stats.min, key.column_type);
		auto max = TryCastStatsBound(key_stats.max, key.column_type);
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

		bool descending = key.direction == OrderType::DESCENDING;
		auto first = descending ? std::move(max_key) : std::move(min_key);
		auto last = descending ? std::move(min_key) : std::move(max_key);
		if (key_stats.null_count > 0) {
			auto &null_end = key.null_order == OrderByNullType::NULLS_FIRST ? first : last;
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
GetPartitionKeyRanges(ClientContext &context, DuckLakeMetadataManager &metadata_manager, TableIndex table_id,
                      const vector<DuckLakeSortPrefixKey> &sort_prefix, const set<DataFileIndex> &partition_files) {
	vector<FieldIndex> column_ids;
	for (auto &key : sort_prefix) {
		column_ids.push_back(key.key.field_id);
	}
	map<DataFileIndex, file_key_ranges_t> ranges;
	for (auto &partition : metadata_manager.GetPartitionFileKeyStats(table_id, column_ids, partition_files)) {
		auto &partition_ranges = ranges[partition.first];
		for (auto &entry : partition.second) {
			partition_ranges.emplace(entry.first, BuildFileKeyRange(context, sort_prefix, entry.second));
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

vector<DuckLakeMergePack> PlanMergePacks(const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                         const vector<DuckLakeMergeFile> &files,
                                         const vector<DuckLakeMergeGroup> &groups,
                                         const vector<file_key_ranges_t> &partition_ranges, idx_t target_file_size) {
	using key_range_ref_t = reference<const DuckLakeFileKeyRange>;
	vector<OrderModifiers> orders;
	for (auto &key : sort_prefix) {
		orders.emplace_back(key.direction, key.null_order);
	}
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
		vector<key_range_ref_t> untouched;
		for (auto &entry : live_ranges) {
			if (!entry.second.lower.empty() && !group_ids.count(entry.first)) {
				untouched.push_back(entry.second);
			}
		}
		std::stable_sort(untouched.begin(), untouched.end(), [&](key_range_ref_t left, key_range_ref_t right) {
			return CompareLowerBounds(left.get().lower, right.get().lower, orders) < 0;
		});
		std::stable_sort(bounded.begin(), bounded.end(),
		                 [&](const pair<idx_t, key_range_ref_t> &left, const pair<idx_t, key_range_ref_t> &right) {
			                 auto &left_range = left.second.get();
			                 auto &right_range = right.second.get();
			                 auto comparison = CompareLowerBounds(left_range.lower, right_range.lower, orders);
			                 if (comparison == 0) {
				                 comparison = CompareUpperBounds(left_range.upper, right_range.upper, orders);
			                 }
			                 return comparison < 0;
		                 });

		// The candidates are added to a pack in the order of their lower bounds. A candidate that starts after the last
		// key of the pack starts a new pack when an untouched file that starts before the candidate reaches past the
		// pack. A candidate whose lower bound equals the upper bound of the pack up to the shorter tuple can share a
		// key with the pack, so it does not start after it. Both orders of bounds are total: a tuple that ends early
		// sorts as if its missing keys were the lowest (lower bound) or the highest (upper bound) value, so it counts
		// as reaching furthest. The untouched files that start before a candidate are therefore a prefix of their order
		// that only grows, and one of them reaches past the pack exactly when the largest of their upper bounds does.
		optional_ptr<const vector<Value>> pack_upper;
		optional_ptr<const vector<Value>> untouched_upper;
		idx_t pack_size = 0;
		idx_t next_untouched = 0;
		for (auto &candidate : bounded) {
			auto &range = candidate.second.get();
			auto file_size = files[candidate.first].size;
			for (; next_untouched < untouched.size() &&
			       CompareLowerBounds(untouched[next_untouched].get().lower, range.lower, orders) < 0;
			     next_untouched++) {
				auto &upper = untouched[next_untouched].get().upper;
				if (!untouched_upper || CompareUpperBounds(upper, *untouched_upper, orders) > 0) {
					untouched_upper = upper;
				}
			}
			if (!pack_upper || MovesAwayFromTarget(pack_size, file_size, target_file_size) ||
			    (CompareBoundTuples(*pack_upper, range.lower, orders) < 0 && untouched_upper &&
			     CompareUpperBounds(*untouched_upper, *pack_upper, orders) > 0)) {
				packs.push_back({{}, group.bind_to_latest});
				pack_upper = range.upper;
				pack_size = 0;
			} else if (CompareUpperBounds(range.upper, *pack_upper, orders) > 0) {
				pack_upper = range.upper;
			}
			packs.back().files.push_back(candidate.first);
			pack_size += file_size;
		}
	}
	return packs;
}

} // namespace duckdb
