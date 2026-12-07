//===----------------------------------------------------------------------===//
//                         DuckDB
//
// storage/ducklake_sort_data.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "storage/ducklake_metadata_info.hpp"

namespace duckdb {

class DuckLakeTableEntry;
class ClientContext;
struct BoundOrderByNode;

struct DuckLakeSort {
	idx_t sort_id = 0;
	//! The id the data files of this transaction reference, see CommitSpecId
	optional_idx local_sort_id;
	vector<DuckLakeSortFieldInfo> fields;

	//! Whether every field is written as a partition key, so the sort orders rows the same in every session
	bool IsStable() const;
	//! The keys of the fields written as partition keys
	vector<DuckLakePartitionField> GetKeys() const;
	//! The id a file sorted by this spec records, invalid unless the sort is stable
	optional_idx WrittenSortId() const;

	//! Build a SQL ORDER BY clause from the bound sort orders, mapping inlined columns
	static string BuildSortOrderSQL(ClientContext &context, const vector<BoundOrderByNode> &orders,
	                                const DuckLakeTableEntry &current_table, const DuckLakeTableEntry &inlined_table);
};

} // namespace duckdb
