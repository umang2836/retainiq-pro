SELECT COUNT(*) AS records, AVG(churn) AS observed_churn, SUM(customer_value) AS customer_value_units,
SUM(expected_value_at_risk) AS expected_value_at_risk FROM holdout_scores;
SELECT * FROM segment_risk ORDER BY expected_value_at_risk DESC;
SELECT record_id,tariff_plan,customer_value,churn_probability,expected_value_at_risk FROM holdout_scores
WHERE churn_probability>=0.5 ORDER BY expected_value_at_risk DESC LIMIT 20;
