-- =====================================================================
-- Credit card default risk profiling  (MySQL 8 version)
-- The Python pipeline runs the same queries on SQLite (src/sql_layer.py).
-- Note: DEFAULT is a reserved word, so MySQL needs backticks around it.
-- =====================================================================

-- 1. Create the table --------------------------------------------------
CREATE DATABASE IF NOT EXISTS credit_risk;
USE credit_risk;

DROP TABLE IF EXISTS credit_clients;
CREATE TABLE credit_clients (
    ID INT PRIMARY KEY,
    LIMIT_BAL DECIMAL(12,2),
    SEX TINYINT, EDUCATION TINYINT, MARRIAGE TINYINT, AGE TINYINT,
    PAY_1 TINYINT, PAY_2 TINYINT, PAY_3 TINYINT, PAY_4 TINYINT, PAY_5 TINYINT, PAY_6 TINYINT,
    BILL_AMT1 DECIMAL(12,2), BILL_AMT2 DECIMAL(12,2), BILL_AMT3 DECIMAL(12,2),
    BILL_AMT4 DECIMAL(12,2), BILL_AMT5 DECIMAL(12,2), BILL_AMT6 DECIMAL(12,2),
    PAY_AMT1 DECIMAL(12,2), PAY_AMT2 DECIMAL(12,2), PAY_AMT3 DECIMAL(12,2),
    PAY_AMT4 DECIMAL(12,2), PAY_AMT5 DECIMAL(12,2), PAY_AMT6 DECIMAL(12,2),
    `DEFAULT` TINYINT
);

-- 2. Load the CSV (adjust the path; or use MySQL Workbench's Table Data Import Wizard)
-- The CSV header says PAY_0; the column list below maps it into PAY_1.
LOAD DATA LOCAL INFILE '/path/to/UCI_Credit_Card.csv'
INTO TABLE credit_clients
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(ID, LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
 PAY_1, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
 BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
 PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6, `DEFAULT`);

-- 3. Portfolio default rate  (expected: 30,000 clients, 6,636 defaulters, 22.1%)
SELECT COUNT(*)                        AS total_clients,
       SUM(`DEFAULT`)                  AS defaulters,
       ROUND(AVG(`DEFAULT`) * 100, 1)  AS default_rate_pct
FROM credit_clients;

-- 4. Default rate by credit-limit band  (expected: 36.1% under 50k vs 13.7% at 300k+)
SELECT credit_band,
       COUNT(*)                        AS clients,
       ROUND(AVG(`DEFAULT`) * 100, 1)  AS default_rate_pct
FROM (
    SELECT `DEFAULT`, LIMIT_BAL,
           CASE WHEN LIMIT_BAL < 50000  THEN '<50k'
                WHEN LIMIT_BAL < 150000 THEN '50k-150k'
                WHEN LIMIT_BAL < 300000 THEN '150k-300k'
                ELSE '300k+' END AS credit_band
    FROM credit_clients
) AS banded
GROUP BY credit_band
ORDER BY MIN(LIMIT_BAL);

-- 5. Default rate by latest repayment status  (expected: 12.8% on time vs 69.1% at 2 months late)
SELECT PAY_1                           AS last_repayment_status,
       COUNT(*)                        AS clients,
       ROUND(AVG(`DEFAULT`) * 100, 1)  AS default_rate_pct
FROM credit_clients
GROUP BY PAY_1
ORDER BY PAY_1;

-- 6. High-risk segment: 2+ months late AND over 80% utilised  (expected: 1,355 clients, 66.0%)
SELECT COUNT(*)                        AS high_risk_clients,
       ROUND(AVG(`DEFAULT`) * 100, 1)  AS default_rate_pct,
       ROUND(AVG(LIMIT_BAL), 0)        AS avg_credit_limit
FROM credit_clients
WHERE PAY_1 >= 2
  AND BILL_AMT1 > 0.8 * LIMIT_BAL;

-- 7. Data-quality check: undocumented EDUCATION codes 0, 5, 6
SELECT EDUCATION,
       COUNT(*)                        AS clients,
       ROUND(AVG(`DEFAULT`) * 100, 1)  AS default_rate_pct
FROM credit_clients
GROUP BY EDUCATION
ORDER BY EDUCATION;
