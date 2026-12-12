//===----------------------------------------------------------------------===//
//                         DuckDB
//
// functions/ducklake_compaction_functions.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "functions/ducklake_table_functions.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "storage/ducklake_transaction.hpp"
#include "storage/ducklake_catalog.hpp"
#include "storage/ducklake_schema_entry.hpp"
#include "storage/ducklake_table_entry.hpp"
#include "storage/ducklake_insert.hpp"
#include "storage/ducklake_multi_file_reader.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_copy_to_file.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "storage/ducklake_compaction.hpp"
#include "functions/ducklake_sort_ranges.hpp"
#include "duckdb/common/multi_file/multi_file_function.hpp"
#include "storage/ducklake_multi_file_list.hpp"
#include "duckdb/planner/tableref/bound_at_clause.hpp"
#include "duckdb/planner/operator/logical_empty_result.hpp"

namespace duckdb {

//! The kind of compaction that the server of a REST catalog performs
enum class RESTCompactionKind { MERGE_ADJACENT, REWRITE_DELETES, FLUSH_INLINED_DATA };
class DuckLakeCatalog;

//! Binds a compaction function of a REST catalog: its server performs the compaction when the function is executed
unique_ptr<LogicalOperator> BindRESTCompaction(TableFunctionBindInput &input, TableIndex bind_index,
                                               DuckLakeCatalog &catalog, RESTCompactionKind kind,
                                               const vector<Identifier> &names, vector<LogicalType> types);
//===--------------------------------------------------------------------===//
// Logical Operator
//===--------------------------------------------------------------------===//
class DuckLakeLogicalCompaction : public LogicalExtensionOperator {
public:
	DuckLakeLogicalCompaction(TableIndex table_index, DuckLakeTableEntry &table,
	                          vector<DuckLakeCompactionFileEntry> source_files_p, string encryption_key_p,
	                          optional_idx partition_id, vector<Value> partition_values_p, optional_idx row_id_start,
	                          CompactionType type)
	    : table_index(table_index), table(table), source_files(std::move(source_files_p)),
	      encryption_key(std::move(encryption_key_p)), partition_id(partition_id),
	      partition_values(std::move(partition_values_p)), row_id_start(row_id_start), type(type) {
	}

	TableIndex table_index;
	DuckLakeTableEntry &table;
	vector<DuckLakeCompactionFileEntry> source_files;
	string encryption_key;
	optional_idx partition_id;
	vector<Value> partition_values;
	optional_idx row_id_start;
	CompactionType type;
	optional_idx sort_id;

public:
	PhysicalOperator &CreatePlan(ClientContext &context, PhysicalPlanGenerator &planner) override;

	string GetName() const override {
		return "DUCKLAKE_COMPACTION";
	}

	string GetExtensionName() const override {
		return "ducklake";
	}
	vector<ColumnBinding> GetColumnBindings() override {
		return GenerateColumnBindings(table_index, GetResultTypes().size());
	}

	void ResolveTypes() override {
		types = GetResultTypes();
	}

	static vector<LogicalType> GetResultTypes() {
		return {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BIGINT, LogicalType::BIGINT};
	}
};

//===--------------------------------------------------------------------===//
// Compaction Command Generator
//===--------------------------------------------------------------------===//
class DuckLakeCompactor {
public:
	DuckLakeCompactor(ClientContext &context, DuckLakeCatalog &catalog, DuckLakeTransaction &transaction,
	                  Binder &binder, TableIndex table_id, CompactionType type, uint64_t max_files,
	                  DuckLakeMergeAdjacentOptions options, double delete_threshold);
	void GenerateCompactions(DuckLakeTableEntry &table, vector<unique_ptr<LogicalOperator>> &compactions);
	//! A global sort, which has sort ranges, sorts the rows of each range and writes them in the order of the ranges
	//! into sorted files of the target size. It plans nothing when the sort cannot be evaluated on the files
	unique_ptr<LogicalOperator> GenerateCompactionCommand(vector<DuckLakeCompactionFileEntry> source_files,
	                                                      bool bind_to_latest_schema,
	                                                      const vector<DuckLakeSortRange> &sort_ranges);
	static vector<OrderByNode> ParseSortOrders(const DuckLakeSort &sort_data);
	//! Bind the DuckDB dialect fields of a sort against a column list + table name (works before a table entry
	//! exists). A field written as a partition key is computed by its partition transform, any other one as SQL.
	static vector<BoundOrderByNode> BindSortOrders(Binder &binder, SchemaCatalogEntry &schema,
	                                               const ColumnList &columns, const DuckLakeFieldData &field_data,
	                                               const Identifier &table_name, TableIndex table_index,
	                                               const DuckLakeSort &sort);
	static DuckLakeTableEntry &GetLatestTableEntry(DuckLakeCatalog &catalog, DuckLakeTransaction &transaction,
	                                               const DuckLakeTableEntry &table);
	static unique_ptr<LogicalOperator>
	PlanRewriteScan(ClientContext &context, Binder &binder, DuckLakeTableEntry &table, DuckLakeCopyInput &copy_input,
	                bool write_snapshot_id,
	                const std::function<unique_ptr<DuckLakeMultiFileList>(DuckLakeFunctionInfo &)> &create_file_list,
	                unique_ptr<LogicalCopyToFile> &copy);

private:
	//! The sorts of the ranges of a global sort, in the order of the ranges. Null when the sort cannot be evaluated on
	//! the files
	unique_ptr<LogicalOperator> PlanRangeSorts(DuckLakeTableEntry &table, const DuckLakeTableEntry &latest_table,
	                                           DuckLakeCopyInput &copy_input, bool write_snapshot_id,
	                                           const vector<DuckLakeFileListEntry> &files_to_scan,
	                                           const vector<DuckLakeSortRange> &sort_ranges,
	                                           unique_ptr<LogicalCopyToFile> &copy);
	optional_ptr<DuckLakeTableEntry> ResolvePartitionSpecTable(DuckLakeTableEntry &table,
	                                                           const DuckLakeCompactionFileEntry &source_file,
	                                                           idx_t partition_id);

	ClientContext &context;
	DuckLakeCatalog &catalog;
	DuckLakeTransaction &transaction;
	Binder &binder;
	TableIndex table_id;
	uint64_t max_files;
	double delete_threshold;
	DuckLakeMergeAdjacentOptions options;

	CompactionType type;
};

} // namespace duckdb
