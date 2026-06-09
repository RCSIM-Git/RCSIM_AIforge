## Performance Journal

* When normalizing large Pandas DataFrames, avoid reassigning columns (e.g., `df['new'] = df['old']`) as it leads to high memory duplication in memory-heavy data loaders. Use `df.rename(columns=mapping, inplace=True)` instead. This reduces memory usage by nearly 50% for duplicated columns and speeds up dataframe operations slightly.
