//===----------------------------------------------------------------------===//
//                         DuckDB
//
// functions/ducklake_sort_layout.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "common/index.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/enums/order_type.hpp"
#include "duckdb/common/map.hpp"
#include "duckdb/common/set.hpp"
#include "duckdb/common/types/value.hpp"
#include "storage/ducklake_partition_data.hpp"

namespace duckdb {
class ClientContext;
class DuckLakeMetadataManager;
class DuckLakeTableEntry;
struct DuckLakeFileKeyStats;

struct DuckLakeSortPrefixKey {
	DuckLakePartitionField key;
	LogicalType column_type;
	//! The type of the key, in which its bounds are compared
	LogicalType type;
	OrderType direction;
	OrderByNullType null_order;
};

//! The leading run of the sort keys whose bounds in a file follow from the min/max statistics of their column: a
//! column whose statistics are in sort order, by itself or under a transform that keeps the order of its values
//! (year, epoch_*). When any field of the sort, at any position, is an SQL expression rather than a column or a
//! partition transform of one, the prefix is empty, even if the fields before it are keys.
vector<DuckLakeSortPrefixKey> GetSortKeyPrefix(DuckLakeTableEntry &table);
//! Why the table has no sort key prefix, naming the first sort field that prevents it
string GetSortKeyPrefixError(DuckLakeTableEntry &table);

//! The bounds of the sort key prefix of one file. Both tuples are in sort order: lower sorts first, and a NULL value is
//! the position of the NULL values of its key. Key i + 1 is only part of a tuple when key i has a single value in the
//! file, so a tuple that ends early bounds all later keys. Empty tuples mean that the file can hold any key
struct DuckLakeFileKeyRange {
	vector<Value> lower;
	vector<Value> upper;
	//! The sort and the write that produced the file
	optional_idx sort_id;
	optional_idx write_id;
};

using file_key_ranges_t = map<DataFileIndex, DuckLakeFileKeyRange>;

//! The key range of rows whose key columns have these statistics, one entry per key of the prefix
DuckLakeFileKeyRange BuildFileKeyRange(ClientContext &context, const vector<DuckLakeSortPrefixKey> &prefix,
                                       const vector<DuckLakeFileKeyStats> &stats);

//! The key ranges of every live file of the table, candidate for compaction or not, that is in the partition of one
//! of partition_files, by that file
map<DataFileIndex, file_key_ranges_t>
GetPartitionKeyRanges(ClientContext &context, DuckLakeMetadataManager &metadata_manager, TableIndex table_id,
                      const vector<DuckLakeSortPrefixKey> &sort_prefix, const set<DataFileIndex> &partition_files);

//! A candidate file of a merge, as the planning of the merge sees it
struct DuckLakeMergeFile {
	DataFileIndex id;
	//! The size that the file adds to the file it is merged into
	idx_t size;
};

//! Candidate files of one group that are merged into one file
struct DuckLakeMergePack {
	vector<idx_t> files;
	//! Whether the files are rewritten under the latest schema
	bool bind_to_latest;
};

//! The candidate files of one schema group of a partition
struct DuckLakeMergeGroup {
	vector<idx_t> files;
	bool bind_to_latest;
	//! The partition of the group, an index into the live ranges of the partitions
	idx_t partition;
};

//! Splits a run of files into the packs that are merged into one file each, adding files to a pack while its size
//! gets closer to the target file size
vector<vector<idx_t>> PackToTargetSize(const vector<DuckLakeMergeFile> &files, const vector<idx_t> &run,
                                       idx_t target_file_size);
//! Plans the merges of a table with a sort key prefix: packs the candidate files of each group, in the order of their
//! key ranges, into files of about the target size. A pack only holds the keys that its own files can hold, and keys
//! between them that no live file outside the group can hold, so a merged file never overlaps a live file that none
//! of its own files overlaps. The files that can hold any key are packed among themselves. files are indexed by the
//! file indexes of the groups. partition_ranges holds the key ranges of all live files of each partition of a group of
//! more than one file
vector<DuckLakeMergePack> PlanMergePacks(const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                         const vector<DuckLakeMergeFile> &files,
                                         const vector<DuckLakeMergeGroup> &groups,
                                         const vector<file_key_ranges_t> &partition_ranges, idx_t target_file_size);

//! Plans the global sort of one group of candidate files: returns the sets of files that are each sorted by one copy
//! into files of the target size. Afterwards every file of the group is sorted by sort_id, and any two files of the
//! group that are not of one sorted copy have key ranges that are apart, so reading the files in the order of their
//! key ranges reads all rows in sort order. Small files are merged with their neighbours in key order unless a live
//! file that is not a candidate lies between them. live_ranges holds the key ranges of all live files of the partition
//! of the group, candidates the candidate files of all groups. full_ties is whether the prefix is the whole sort, so
//! that rows with equal prefix keys are in sort order in any order
vector<vector<idx_t>> PlanGlobalSort(const vector<DuckLakeSortPrefixKey> &sort_prefix, bool full_ties, idx_t sort_id,
                                     const vector<DuckLakeMergeFile> &files, const vector<idx_t> &group,
                                     const file_key_ranges_t &live_ranges, const set<DataFileIndex> &candidates,
                                     idx_t target_file_size);

//! A row group of a file, or a whole file, with the bounds of its keys and its row count
struct DuckLakeRowGroupBounds {
	DuckLakeFileKeyRange range;
	idx_t rows;
};

//! The cuts that split the rows of the row groups into ranges of about range_rows rows each, in sort order. A row is
//! at or after a cut when its keys sort at or after the keys of the cut, up to the length of the cut, so a cut of fewer
//! keys puts all rows that share its keys on one side. The cuts are bounds of the row groups, and the rows of a row
//! group are taken to be spread evenly over the stretches between the cuts that its bounds can hold. A last range of
//! less than half that size is part of the range before it. Empty when no cut is possible
vector<vector<Value>> ChooseRangeCuts(const vector<DuckLakeSortPrefixKey> &sort_prefix,
                                      const vector<DuckLakeRowGroupBounds> &row_groups, idx_t range_rows);
//! Whether a file with this key range can hold a row at or after lower and before upper, an empty cut leaves its end
//! open
bool KeyRangeIntersects(const vector<DuckLakeSortPrefixKey> &sort_prefix, const DuckLakeFileKeyRange &range,
                        const vector<Value> &lower, const vector<Value> &upper);

} // namespace duckdb
