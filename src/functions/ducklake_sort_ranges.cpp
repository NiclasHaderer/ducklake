#include "functions/ducklake_sort_ranges.hpp"

#include "common/ducklake_name_map.hpp"
#include "common/parquet_file_scanner.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/row/tuple_data_collection.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/logging/logger.hpp"
#include "duckdb/parallel/task_executor.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/statistics/string_stats.hpp"
#include "storage/ducklake_metadata_info.hpp"
#include "storage/ducklake_stats.hpp"
#include "storage/ducklake_table_entry.hpp"
#include "storage/ducklake_transaction.hpp"

namespace duckdb {

//! The bytes that a sort takes per byte of the rows it holds, about one and a half, rounded up
static constexpr idx_t SORT_BYTES_PER_ROW_BYTE = 2;
//! The rows of a file that are decoded to measure the bytes of a row whose width the types do not give
static constexpr idx_t SAMPLE_ROWS = 8 * STANDARD_VECTOR_SIZE;

//! The width of a value of the field as far as its type gives it, setting variable_width when it holds strings or lists
static idx_t GetFixedWidth(const DuckLakeFieldId &field, bool &variable_width) {
	auto physical_type = field.Type().InternalType();
	// a VARIANT is stored as a struct of lists, but has no child fields
	if (field.Type().id() == LogicalTypeId::STRUCT) {
		idx_t width = 0;
		for (auto &child : field.Children()) {
			width += GetFixedWidth(*child, variable_width);
		}
		return width;
	}
	if (!TypeIsConstantSize(physical_type)) {
		variable_width = true;
	}
	return GetTypeIdSize(physical_type);
}

//! The bytes that a sort of the rows of the files takes. Rows with strings or lists are measured on the first rows of
//! the largest file, decoded. The size of the files bounds them by no factor: a string that repeats in every row is
//! stored once per row group
static idx_t EstimateSortBytes(ClientContext &context, DuckLakeTableEntry &table,
                               const vector<DuckLakeCompactionFileEntry> &files, idx_t rows) {
	// the row id and snapshot id that a compaction writes
	idx_t row_width = 2 * sizeof(int64_t);
	bool variable_width = false;
	for (auto &field : table.GetFieldData().GetFieldIds()) {
		row_width += GetFixedWidth(*field, variable_width);
	}
	if (!variable_width) {
		return rows * row_width * SORT_BYTES_PER_ROW_BYTE;
	}
	auto &largest =
	    *std::max_element(files.begin(), files.end(),
	                      [](const DuckLakeCompactionFileEntry &left, const DuckLakeCompactionFileEntry &right) {
		                      return left.file.row_count < right.file.row_count;
	                      });
	ParquetFileScanner scanner(context, largest.file.data, true);
	auto &types = scanner.GetTypes();
	TupleDataLayout layout;
	layout.Initialize(types, TupleDataValidityType::CAN_HAVE_NULL_VALUES);
	TupleDataChunkState chunk_state;
	TupleDataCollection::InitializeChunkState(chunk_state, types);
	DataChunk chunk;
	chunk.Initialize(context, types);
	idx_t sampled_rows = 0;
	idx_t sampled_bytes = 0;
	while (sampled_rows < SAMPLE_ROWS && scanner.Scan(chunk)) {
		// a row as a sort holds it: its fixed width in the layout, and its strings and lists on the heap
		TupleDataCollection::ToUnifiedFormat(chunk_state, chunk);
		TupleDataCollection::ComputeHeapSizes(chunk_state, chunk, *FlatVector::IncrementalSelectionVector(),
		                                      chunk.size());
		auto heap_sizes = FlatVector::GetData<idx_t>(chunk_state.heap_sizes);
		for (idx_t row_idx = 0; row_idx < chunk.size(); row_idx++) {
			sampled_bytes += layout.GetRowWidth() + heap_sizes[row_idx];
		}
		sampled_rows += chunk.size();
	}
	// the file lacks the columns added after it was written, whose width the types give
	auto sampled_width = 2 * sizeof(int64_t) + sampled_bytes / MaxValue<idx_t>(sampled_rows, 1);
	return rows * MaxValue(row_width, sampled_width) * SORT_BYTES_PER_ROW_BYTE;
}

//! The statistics of a key column in a row group, as the catalog would have them for a file, with the bounds in type
static DuckLakeFileKeyStats GetRowGroupKeyStats(const PartitionStatistics &row_group, idx_t column_idx,
                                                const LogicalType &type) {
	DuckLakeFileKeyStats result;
	if (!row_group.partition_row_group) {
		return result;
	}
	auto stats = row_group.partition_row_group->GetColumnStatistics(StorageIndex(column_idx));
	if (!stats) {
		return result;
	}
	result.has_stats = true;
	// BuildFileKeyRange only asks whether each count is zero
	result.null_count = stats->CanHaveNull() ? 1 : 0;
	result.value_count = stats->CanHaveNoNull() ? 1 : 0;
	switch (stats->GetStatsType()) {
	case StatisticsType::NUMERIC_STATS: {
		if (!NumericStats::HasMinMax(*stats)) {
			return result;
		}
		result.has_min_max = true;
		// The scan casts the values of a file written before a retype to TIMESTAMP WITH TIME ZONE in the session
		// TimeZone, while a cast of the bounds takes them as UTC, so the bounds would be off by the zone offset
		if (stats->GetType() != type && StatsBoundsRequireOffset(type)) {
			return result;
		}
		result.min = NumericStats::Min(*stats).DefaultTryCastAs(type);
		result.max = NumericStats::Max(*stats).DefaultTryCastAs(type);
		// the reader already takes NaN as the maximum of a row group that can hold NaN
		result.can_contain_nan = false;
		return result;
	}
	case StatisticsType::STRING_STATS: {
		if (!StringStats::HasMinMax(*stats)) {
			return result;
		}
		auto min = StringStats::Min(*stats);
		auto max = StringStats::Max(*stats);
		// a bound that the writer truncated within a character is no string value
		if (!Value::StringIsValid(min) || !Value::StringIsValid(max)) {
			return result;
		}
		result.has_min_max = true;
		result.min = TryCastStatsBound(min, type);
		result.max = TryCastStatsBound(max, type);
		result.min_is_exact = StringStats::GetMinType(*stats) == StringStatsType::EXACT_STATS;
		result.max_is_exact = StringStats::GetMaxType(*stats) == StringStatsType::EXACT_STATS;
		return result;
	}
	default:
		return result;
	}
}

namespace {
//! The statistics of the key columns in one row group of a file
struct RowGroupKeyStats {
	idx_t rows;
	vector<DuckLakeFileKeyStats> key_stats;
};

//! Reads the statistics of the key columns in the row groups of a file, none when the file lacks a key column
class DuckLakeReadFooterTask : public BaseExecutorTask {
public:
	//! mapped_names names each key column in a file with a name map, empty for a key the file does not hold. Without
	//! a name map, the columns are found by their field ids
	DuckLakeReadFooterTask(TaskExecutor &executor, ClientContext &context, const vector<DuckLakeSortPrefixKey> &prefix,
	                       const DuckLakeFileData &file, vector<string> mapped_names,
	                       vector<RowGroupKeyStats> &row_groups)
	    : BaseExecutorTask(executor), context(context), prefix(prefix), file(file),
	      mapped_names(std::move(mapped_names)), row_groups(row_groups) {
	}

	void ExecuteTask() override {
		ParquetFileScanner footer(context, file, true);
		auto &columns = footer.GetFileColumns();
		vector<idx_t> key_columns;
		for (idx_t key_idx = 0; key_idx < prefix.size(); key_idx++) {
			auto field_id = Value::INTEGER(NumericCast<int32_t>(prefix[key_idx].key.field_id.index));
			optional_idx key_column;
			for (idx_t column_idx = 0; column_idx < columns.size(); column_idx++) {
				auto &column = columns[column_idx];
				bool holds_key = mapped_names.empty() ? Value::NotDistinctFrom(column.identifier, field_id)
				                                      : !mapped_names[key_idx].empty() &&
				                                            column.name.GetIdentifierName() == mapped_names[key_idx];
				if (holds_key) {
					key_column = column_idx;
				}
			}
			if (!key_column.IsValid()) {
				return;
			}
			key_columns.push_back(key_column.GetIndex());
		}
		for (auto &row_group : footer.GetRowGroups()) {
			RowGroupKeyStats stats {row_group.count, {}};
			for (idx_t key_idx = 0; key_idx < key_columns.size(); key_idx++) {
				stats.key_stats.push_back(
				    GetRowGroupKeyStats(row_group, key_columns[key_idx], prefix[key_idx].column_type));
			}
			row_groups.push_back(std::move(stats));
		}
	}

	string TaskType() const override {
		return "DuckLakeReadFooterTask";
	}

private:
	ClientContext &context;
	const vector<DuckLakeSortPrefixKey> &prefix;
	const DuckLakeFileData &file;
	vector<string> mapped_names;
	vector<RowGroupKeyStats> &row_groups;
};
} // namespace

//! The row groups of the files, read from their footers in parallel. A file whose footer has no bounds of a key, as it
//! lacks the column or its name map takes it from the path, is one row group with the key range of the file
static vector<DuckLakeRowGroupBounds> ReadRowGroupBounds(ClientContext &context, DuckLakeTransaction &transaction,
                                                         const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                                         const vector<DuckLakeCompactionFileEntry> &files,
                                                         const vector<DuckLakeFileKeyRange> &file_ranges) {
	vector<vector<RowGroupKeyStats>> key_stats(files.size());
	TaskExecutor executor(context);
	for (idx_t file_idx = 0; file_idx < files.size(); file_idx++) {
		auto &file = files[file_idx].file;
		vector<string> mapped_names;
		if (file.mapping_id.IsValid()) {
			auto name_map = transaction.GetMappingById(file.mapping_id);
			mapped_names.resize(sort_prefix.size());
			for (idx_t key_idx = 0; key_idx < sort_prefix.size(); key_idx++) {
				for (auto &column : name_map->column_maps) {
					if (column->target_field_id == sort_prefix[key_idx].key.field_id && !column->hive_partition) {
						mapped_names[key_idx] = column->source_name;
					}
				}
			}
		}
		executor.ScheduleTask(make_uniq<DuckLakeReadFooterTask>(executor, context, sort_prefix, file.data,
		                                                        std::move(mapped_names), key_stats[file_idx]));
	}
	executor.WorkOnTasks();
	vector<DuckLakeRowGroupBounds> row_groups;
	for (idx_t file_idx = 0; file_idx < files.size(); file_idx++) {
		if (key_stats[file_idx].empty()) {
			row_groups.push_back({file_ranges[file_idx], files[file_idx].file.row_count});
		}
		for (auto &row_group : key_stats[file_idx]) {
			row_groups.push_back({BuildFileKeyRange(context, sort_prefix, row_group.key_stats), row_group.rows});
		}
	}
	return row_groups;
}

vector<DuckLakeSortRange> PlanSortRanges(ClientContext &context, DuckLakeTransaction &transaction,
                                         DuckLakeTableEntry &table, const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                         const vector<DuckLakeCompactionFileEntry> &files,
                                         const vector<DuckLakeFileKeyRange> &file_ranges) {
	idx_t rows = 0;
	for (auto &file : files) {
		rows += file.file.row_count;
	}
	auto sort_bytes = EstimateSortBytes(context, table, files, rows);
	auto memory_limit = BufferManager::GetBufferManager(context).GetMaxMemory();
	// A sort that fits in the memory limit sorts all rows at once, a larger one is cut into ranges that each fit in an
	// eighth of it
	vector<DuckLakeRowGroupBounds> row_groups;
	vector<DuckLakeSortRange> ranges(1);
	if (sort_bytes > memory_limit) {
		auto range_rows =
		    MaxValue<idx_t>(static_cast<idx_t>(static_cast<double>(memory_limit / 8) / static_cast<double>(sort_bytes) *
		                                       static_cast<double>(rows)),
		                    1);
		row_groups = ReadRowGroupBounds(context, transaction, sort_prefix, files, file_ranges);
		auto cuts = ChooseRangeCuts(sort_prefix, row_groups, range_rows);
		ranges.resize(cuts.size() + 1);
		for (idx_t cut_idx = 0; cut_idx < cuts.size(); cut_idx++) {
			ranges[cut_idx].upper = cuts[cut_idx];
			ranges[cut_idx + 1].lower = std::move(cuts[cut_idx]);
		}
	}
	// The scan of a range reads the row groups that can hold its rows. When the ranges would each read nearly all rows,
	// as when every row group spans all keys, the cuts do not split the work and one sort of all rows does less.
	// Otherwise a sort that does not fit is cut however often its rows are read, as one sort can run out of memory.
	idx_t read_rows = 0;
	for (auto &range : ranges) {
		for (auto &row_group : row_groups) {
			if (KeyRangeIntersects(sort_prefix, row_group.range, range.lower, range.upper)) {
				read_rows += row_group.rows;
			}
		}
	}
	if (read_rows * 10 > rows * ranges.size() * 9) {
		ranges.resize(1);
		ranges[0].upper.clear();
	}
	DUCKDB_LOG_DEBUG(context, StringUtil::Format("DuckLake global sort of table %s: %d file(s) of %d rows, %d sort "
	                                             "bytes, %d row group(s), %d range(s)",
	                                             table.name.GetIdentifierName(), files.size(), rows, sort_bytes,
	                                             row_groups.size(), ranges.size()));
	for (auto &range : ranges) {
		for (idx_t file_idx = 0; file_idx < files.size(); file_idx++) {
			if (KeyRangeIntersects(sort_prefix, file_ranges[file_idx], range.lower, range.upper)) {
				range.files.push_back(file_idx);
			}
		}
	}
	ranges.erase(std::remove_if(ranges.begin(), ranges.end(),
	                            [](const DuckLakeSortRange &range) { return range.files.empty(); }),
	             ranges.end());
	return ranges;
}

//! create_sort_key over the first keys of a row and over the keys of a cut, compared
static unique_ptr<Expression> CompareToCut(ClientContext &context, ExpressionType comparison,
                                           const vector<BoundOrderByNode> &orders, const vector<Value> &cut) {
	vector<unique_ptr<Expression>> row_keys;
	vector<unique_ptr<Expression>> cut_keys;
	for (idx_t key_idx = 0; key_idx < cut.size(); key_idx++) {
		auto &order = orders[key_idx];
		D_ASSERT(order.expression->GetReturnType() == cut[key_idx].type());
		auto modifier =
		    Value(StringUtil::Format("%s %s", order.type == OrderType::DESCENDING ? "DESC" : "ASC",
		                             order.null_order == OrderByNullType::NULLS_FIRST ? "NULLS FIRST" : "NULLS LAST"));
		row_keys.push_back(order.expression->Copy());
		row_keys.push_back(make_uniq<BoundConstantExpression>(modifier));
		cut_keys.push_back(make_uniq<BoundConstantExpression>(cut[key_idx]));
		cut_keys.push_back(make_uniq<BoundConstantExpression>(modifier));
	}
	FunctionBinder function_binder(context);
	return BoundComparisonExpression::Create(
	    comparison, function_binder.BindScalarFunction(DEFAULT_SCHEMA, "create_sort_key", std::move(row_keys)),
	    function_binder.BindScalarFunction(DEFAULT_SCHEMA, "create_sort_key", std::move(cut_keys)));
}

//! a / b rounded up, for b > 0
static int64_t CeilDivide(int64_t a, int64_t b) {
	return a / b + (a % b > 0);
}

//! a / b rounded down, for b > 0
static int64_t FloorDivide(int64_t a, int64_t b) {
	return a / b - (a % b < 0);
}

//! The first microsecond since 1970, in UTC, whose transform is at least key_value, none when it is out of range. year
//! is the calendar year, and epoch_* counts the date parts since 1970, rounding down
static optional<int64_t> GetFirstMicros(DuckLakeTransformType transform, int64_t key_value) {
	int64_t days;
	switch (transform) {
	case DuckLakeTransformType::EPOCH_HOUR: {
		int64_t micros;
		if (!TryMultiplyOperator::Operation(key_value, Interval::MICROS_PER_HOUR, micros)) {
			return nullopt;
		}
		return micros;
	}
	case DuckLakeTransformType::EPOCH_DAY:
		days = key_value;
		break;
	case DuckLakeTransformType::YEAR:
	case DuckLakeTransformType::EPOCH_YEAR:
	case DuckLakeTransformType::EPOCH_MONTH: {
		int64_t year = key_value;
		int64_t month = 0;
		if (transform == DuckLakeTransformType::EPOCH_YEAR) {
			year = 1970 + key_value;
		} else if (transform == DuckLakeTransformType::EPOCH_MONTH) {
			year = 1970 + FloorDivide(key_value, Interval::MONTHS_PER_YEAR);
			month = key_value - FloorDivide(key_value, Interval::MONTHS_PER_YEAR) * Interval::MONTHS_PER_YEAR;
		}
		date_t date;
		if (year < NumericLimits<int32_t>::Minimum() || year > NumericLimits<int32_t>::Maximum() ||
		    !Date::TryFromDate(NumericCast<int32_t>(year), NumericCast<int32_t>(month + 1), 1, date)) {
			return nullopt;
		}
		days = date.days;
		break;
	}
	default:
		return nullopt;
	}
	int64_t micros;
	if (!TryMultiplyOperator::Operation(days, Interval::MICROS_PER_DAY, micros)) {
		return nullopt;
	}
	return micros;
}

//! The smallest value of the column of a key whose transform is at least key_value, none when it is out of range
static optional<Value> GetFirstColumnValue(const DuckLakeSortPrefixKey &key, int64_t key_value) {
	auto micros = GetFirstMicros(key.key.transform.type, key_value);
	if (!micros) {
		return nullopt;
	}
	switch (key.column_type.id()) {
	case LogicalTypeId::DATE: {
		auto days = CeilDivide(*micros, Interval::MICROS_PER_DAY);
		// the largest and the smallest day are the infinite dates
		if (days <= -NumericLimits<int32_t>::Maximum() || days >= NumericLimits<int32_t>::Maximum()) {
			return nullopt;
		}
		return Value::DATE(date_t(NumericCast<int32_t>(days)));
	}
	case LogicalTypeId::TIMESTAMP_SEC:
		return Value::TIMESTAMPSEC(timestamp_sec_t(CeilDivide(*micros, Interval::MICROS_PER_SEC)));
	case LogicalTypeId::TIMESTAMP_MS:
		return Value::TIMESTAMPMS(timestamp_ms_t(CeilDivide(*micros, Interval::MICROS_PER_MSEC)));
	case LogicalTypeId::TIMESTAMP:
		return Value::TIMESTAMP(timestamp_t(*micros));
	case LogicalTypeId::TIMESTAMP_TZ:
		return Value::TIMESTAMPTZ(timestamp_tz_t(*micros));
	case LogicalTypeId::TIMESTAMP_NS:
	case LogicalTypeId::TIMESTAMP_TZ_NS: {
		// year rounds the nanoseconds of a TIMESTAMP_NS to microseconds, which can take a value into the next year,
		// the other transforms floor them
		if (key.column_type.id() == LogicalTypeId::TIMESTAMP_NS &&
		    key.key.transform.type == DuckLakeTransformType::YEAR) {
			return nullopt;
		}
		int64_t nanos;
		if (!TryMultiplyOperator::Operation(*micros, Interval::NANOS_PER_MICRO, nanos)) {
			return nullopt;
		}
		if (key.column_type.id() == LogicalTypeId::TIMESTAMP_NS) {
			return Value::TIMESTAMPNS(timestamp_ns_t(nanos));
		}
		return Value::TIMESTAMPTZNS(timestamp_tz_ns_t(nanos));
	}
	default:
		return nullopt;
	}
}

//! The column of a key as the scan reads it, null when the scan does not read it in the type of the key
static unique_ptr<Expression> GetKeyColumn(const DuckLakeSortPrefixKey &key, const Expression &expression) {
	unique_ptr<Expression> column;
	ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
	    expression, [&](const BoundColumnRefExpression &column_ref) {
		    if (column_ref.GetReturnType() == key.column_type) {
			    column = column_ref.Copy();
		    }
	    });
	return column;
}

//! A predicate on the column of a key that holds for every row whose key sorts at or after (at_or_after) or at or
//! before the bound, which a scan can check against the statistics of a row group. Null when every row passes, or when
//! the scan does not read the column in its type
static unique_ptr<Expression> KeyBoundPredicate(const DuckLakeSortPrefixKey &key, const BoundOrderByNode &order,
                                                const Value &bound, bool at_or_after) {
	auto column = GetKeyColumn(key, *order.expression);
	if (!column) {
		return nullptr;
	}
	bool transformed = key.key.transform.type != DuckLakeTransformType::IDENTITY;
	// the rows whose key is NULL: those whose column is NULL, and under a transform those whose column is infinite
	unique_ptr<Expression> null_keys =
	    BoundComparisonExpression::Create(ExpressionType::COMPARE_NOT_DISTINCT_FROM, column->Copy(),
	                                      make_uniq<BoundConstantExpression>(Value(key.column_type)));
	if (transformed) {
		for (auto infinity : {"infinity", "-infinity"}) {
			auto is_infinite = BoundComparisonExpression::Create(
			    ExpressionType::COMPARE_EQUAL, column->Copy(),
			    make_uniq<BoundConstantExpression>(Value(infinity).DefaultCastAs(key.column_type)));
			null_keys = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR, std::move(null_keys),
			                                                  std::move(is_infinite));
		}
	}
	bool nulls_first = order.null_order == OrderByNullType::NULLS_FIRST;
	if (bound.IsNull()) {
		// only NULL sorts at or after NULL when NULLs are last, and at or before it when they are first
		return at_or_after == nulls_first ? nullptr : std::move(null_keys);
	}
	bool greater = at_or_after != (order.type == OrderType::DESCENDING);
	unique_ptr<Expression> predicate;
	if (!transformed) {
		predicate = BoundComparisonExpression::Create(greater ? ExpressionType::COMPARE_GREATERTHANOREQUALTO
		                                                      : ExpressionType::COMPARE_LESSTHANOREQUALTO,
		                                              std::move(column), make_uniq<BoundConstantExpression>(bound));
	} else {
		// A transform keeps the order of the values: a key at least the bound is a value at least the first one of the
		// bound, and a key at most the bound is a value before the first one past it
		auto key_value = bound.GetValue<int64_t>();
		optional<Value> first_value;
		if (greater) {
			first_value = GetFirstColumnValue(key, key_value);
		} else if (key_value < NumericLimits<int64_t>::Maximum()) {
			first_value = GetFirstColumnValue(key, key_value + 1);
		}
		if (!first_value) {
			return nullptr;
		}
		predicate = BoundComparisonExpression::Create(
		    greater ? ExpressionType::COMPARE_GREATERTHANOREQUALTO : ExpressionType::COMPARE_LESSTHAN,
		    std::move(column), make_uniq<BoundConstantExpression>(*first_value));
	}
	if (at_or_after == nulls_first) {
		return predicate;
	}
	return make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_OR, std::move(predicate),
	                                             std::move(null_keys));
}

unique_ptr<LogicalOperator> FilterSortRange(ClientContext &context, unique_ptr<LogicalOperator> scan,
                                            const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                            const vector<BoundOrderByNode> &orders, const DuckLakeSortRange &range) {
	if (range.lower.empty() && range.upper.empty()) {
		return scan;
	}
	auto filter = make_uniq<LogicalFilter>();
	if (!range.lower.empty()) {
		filter->expressions.push_back(
		    CompareToCut(context, ExpressionType::COMPARE_GREATERTHANOREQUALTO, orders, range.lower));
	}
	if (!range.upper.empty()) {
		filter->expressions.push_back(CompareToCut(context, ExpressionType::COMPARE_LESSTHAN, orders, range.upper));
	}
	// The rows of the range have the keys that the cuts share, and the next key between its values in the cuts. That
	// implies a predicate on the column of each such key, which the scan checks against the statistics of each row
	// group to skip those that hold no row of the range.
	for (idx_t key_idx = 0; key_idx < orders.size(); key_idx++) {
		optional_ptr<const Value> lower = key_idx < range.lower.size() ? &range.lower[key_idx] : nullptr;
		optional_ptr<const Value> upper = key_idx < range.upper.size() ? &range.upper[key_idx] : nullptr;
		auto at_or_after_lower =
		    lower ? KeyBoundPredicate(sort_prefix[key_idx], orders[key_idx], *lower, true) : nullptr;
		auto at_or_before_upper =
		    upper ? KeyBoundPredicate(sort_prefix[key_idx], orders[key_idx], *upper, false) : nullptr;
		for (auto predicate : {&at_or_after_lower, &at_or_before_upper}) {
			if (*predicate) {
				filter->expressions.push_back(std::move(*predicate));
			}
		}
		if (!lower || !upper || !Value::NotDistinctFrom(*lower, *upper)) {
			break;
		}
	}
	filter->children.push_back(std::move(scan));
	return std::move(filter);
}

} // namespace duckdb
