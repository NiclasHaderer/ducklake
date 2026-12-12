//===----------------------------------------------------------------------===//
//                         DuckDB
//
// functions/ducklake_sort_ranges.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "functions/ducklake_sort_layout.hpp"

namespace duckdb {
class DuckLakeTransaction;
class LogicalOperator;
struct BoundOrderByNode;
struct DuckLakeCompactionFileEntry;

//! The rows of a global sort that one sort orders: those whose keys sort at or after lower and before upper, each
//! compared up to the length of the cut. An empty cut leaves its end open
struct DuckLakeSortRange {
	vector<Value> lower;
	vector<Value> upper;
	//! The files that can hold rows of the range, as indexes into the files of the global sort
	vector<idx_t> files;
};

//! Splits a global sort of files that does not fit in the memory limit into ranges in sort order, each of the rows that
//! a sort holds in an eighth of it. The ranges are cut at the bounds of the row groups of the files, read from their
//! footers, and the sort is one range when they would not split the rows. file_ranges holds the key range of each file
vector<DuckLakeSortRange> PlanSortRanges(ClientContext &context, DuckLakeTransaction &transaction,
                                         DuckLakeTableEntry &table, const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                         const vector<DuckLakeCompactionFileEntry> &files,
                                         const vector<DuckLakeFileKeyRange> &file_ranges);

//! Filters a scan to the rows of a range. sort_prefix holds the keys of the cuts, and orders is the sort bound to the
//! scan, which starts with them
unique_ptr<LogicalOperator> FilterSortRange(ClientContext &context, unique_ptr<LogicalOperator> scan,
                                            const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                            const vector<BoundOrderByNode> &orders, const DuckLakeSortRange &range);

} // namespace duckdb
