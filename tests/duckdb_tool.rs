#![cfg(feature = "data-duckdb")]

use std::fs;

use tempfile::tempdir;

use argocu::tools::data::query_data;

#[test]
fn queries_csv_and_json_formats_types_and_blocks_external_access() {
    let tmp = tempdir().unwrap();
    let csv = tmp.path().join("sales.csv");
    fs::write(&csv, "item,qty,day,unit_price\napple,3,2026-01-15,1.50\npear,7,2026-01-16,2.25\napple,2,2026-01-17,1.50\n").unwrap();

    let json_path = tmp.path().join("prices.jsonl");
    fs::write(
        &json_path,
        "{\"item\":\"apple\",\"price\":2}\n{\"item\":\"pear\",\"price\":5}\n",
    )
    .unwrap();

    let res = query_data(
        &[("sales".into(), csv.clone()), ("prices".into(), json_path)],
        "SELECT s.item, SUM(s.qty) AS total, SUM(s.qty * p.price) AS revenue, MIN(s.day) AS first_day, CAST(12.34 AS DECIMAL(10,2)) AS dec \
         FROM sales s JOIN prices p USING (item) GROUP BY s.item ORDER BY s.item",
        Some(10),
        65_536,
        None,
    )
    .unwrap();
    let rows = res["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["item"], "apple");
    assert_eq!(rows[0]["total"], 5);
    assert_eq!(rows[0]["revenue"], 10);
    assert_eq!(rows[0]["first_day"], "2026-01-15");
    assert_eq!(rows[0]["dec"], "12.34");

    // Output byte cap truncates oversized single rows cleanly.
    let big = query_data(
        &[],
        "SELECT repeat('a', 10000) AS big_col",
        Some(10),
        512,
        None,
    )
    .unwrap();
    assert_eq!(big["truncated"], true);
    assert!(big["rows"].as_array().unwrap().is_empty());

    // Invalid alias and DuckDB glob metacharacters fail closed.
    assert!(
        query_data(
            &[("bad;name".into(), csv.clone())],
            "SELECT 1",
            None,
            4096,
            None
        )
        .is_err()
    );
    let glob_file = tmp.path().join("report_[1].csv");
    fs::write(&glob_file, "a\n1\n").unwrap();
    assert!(
        query_data(
            &[("r".into(), glob_file)],
            "SELECT * FROM r",
            None,
            4096,
            None
        )
        .is_err()
    );

    // External filesystem access is locked after loading declared bindings.
    let secret = tmp.path().join("secret.csv");
    fs::write(&secret, "k\nv\n").unwrap();
    let read_attempt = format!("SELECT * FROM read_csv_auto('{}')", secret.display());
    assert!(
        query_data(
            &[("sales".into(), csv.clone())],
            &read_attempt,
            None,
            4096,
            None
        )
        .is_err()
    );

    let out_file = tmp.path().join("exfil.csv");
    let copy_attempt = format!("COPY sales TO '{}'", out_file.display());
    assert!(query_data(&[("sales".into(), csv)], &copy_attempt, None, 4096, None).is_err());
    assert!(!out_file.exists());
}
