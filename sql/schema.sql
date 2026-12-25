CREATE UNIQUE INDEX IF NOT EXISTS idx_customer ON customers(record_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_holdout ON holdout_scores(record_id);
CREATE VIEW IF NOT EXISTS segment_risk AS
SELECT tariff_plan, complaints, COUNT(*) AS records, AVG(churn) AS actual_churn,
AVG(churn_probability) AS predicted_churn, SUM(customer_value) AS customer_value_units,
SUM(expected_value_at_risk) AS expected_value_at_risk
FROM holdout_scores GROUP BY tariff_plan, complaints;
