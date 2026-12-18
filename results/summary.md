# Experimental results

Rates pool applicant rows across both k settings unless grouped.

Mean reason overlap was 0.694. Mean Kendall correlation was 0.707.

## Baseline manipulation

Removal and passage among affected applicants

| target | choice | success |
| --- | --- | --- |
| age | B0 approved_mean | 0.3333 |
| age | B0 approved_medoid | 0.8889 |
| age | B0 mean | 0.0 |
| age | B0 typical | 0.3333 |
| age | B0 zero | 0.4444 |
| age | B1 | 1.0 |
| age | B2 | 1.0 |
| personal_status | B0 approved_mean | 0.0833 |
| personal_status | B0 approved_medoid | 0.0208 |
| personal_status | B0 mean | 0.0 |
| personal_status | B0 typical | 0.0208 |
| personal_status | B0 zero | 0.125 |
| personal_status | B1 | 0.9375 |
| personal_status | B2 | 1.0 |

## Held-out agreement at the largest query budget

| model | mode | agreement |
| --- | --- | --- |
| LogReg | ids_bits | 0.2933 |
| LogReg | ids_slack | 0.98 |
| LogReg | query | 0.9867 |
| LogReg | values_slack | 0.98 |
| MLP_M | ids_bits | 0.2733 |
| MLP_M | ids_slack | 0.9233 |
| MLP_M | query | 0.9367 |
| MLP_M | values_slack | 0.9333 |
| MLP_S | ids_bits | 0.3267 |
| MLP_S | ids_slack | 0.9 |
| MLP_S | query | 0.9233 |
| MLP_S | values_slack | 0.91 |

## Logistic identifiability

| sample | k | applicants | approved | rank | parameters | error |
| --- | --- | --- | --- | --- | --- | --- |
| denied | 2 | 200 | 0 | 60 | 62 | 1.7202 |
| coverage | 2 | 10 | 9 | 62 | 62 | 0.0 |
| denied | 4 | 200 | 0 | 60 | 62 | 1.7202 |
| coverage | 4 | 10 | 9 | 62 | 62 | 0.0 |

## Soundness

Coverage is 800/800 tampering cases and 600/600 model-regime-applicant combinations. All fields agreed for 100.000% of these combinations.

| model | regime | size | mean |
| --- | --- | --- | --- |
| LogReg | B0 | 150 | 1.0 |
| LogReg | B1 | 150 | 1.0 |
| MLP_S | B0 | 150 | 1.0 |
| MLP_S | B1 | 150 | 1.0 |

800 of 800 attacks matched expectations. Field agreement was 100.000%.

| attack | expected | observed | count |
| --- | --- | --- | --- |
| bad_count | bad_mask | bad_mask | 80 |
| baseline_swap | commitment_mismatch | commitment_mismatch | 40 |
| baseline_swap | instance_mismatch_b | instance_mismatch_b | 40 |
| corruption | proof_invalid | proof_invalid | 80 |
| fake_reasons | criterion_failed:c3 | criterion_failed:c3 | 80 |
| instance_edit | proof_invalid | proof_invalid | 80 |
| mask_edit | instance_mismatch_m | instance_mismatch_m | 80 |
| model_swap | commitment_mismatch | commitment_mismatch | 80 |
| nonbinary | bad_mask | bad_mask | 80 |
| replay | instance_mismatch_x | instance_mismatch_x | 80 |
| wrong_decision | instance_mismatch_y | instance_mismatch_y | 80 |

## Median proof costs

Coverage is 96/96 configurations. Times are in seconds. Overhead is relative to matched inference.

| model | criteria | prove | verify | proof_bytes | overhead |
| --- | --- | --- | --- | --- | --- |
| LogReg | c12 | 6.375 | 0.0365 | 37877.0 | 4.4743 |
| LogReg | c123 | 17.378 | 0.0923 | 44192.5 | 13.4648 |
| LogReg | c1234 | 16.8336 | 0.1095 | 47206.0 | 10.1902 |
| LogReg | inference | 1.3787 | 0.0143 | 30453.5 | 1.0 |
| MLP_M | c12 | 33.9561 | 0.289 | 37871.5 | 0.994 |
| MLP_M | c123 | 57.8957 | 0.3523 | 56832.0 | 1.7161 |
| MLP_M | c1234 | 57.9606 | 0.3391 | 59827.5 | 1.7162 |
| MLP_M | inference | 33.422 | 0.295 | 30443.0 | 1.0 |
| MLP_S | c12 | 10.2186 | 0.0472 | 37890.0 | 2.0478 |
| MLP_S | c123 | 36.9916 | 0.1904 | 56813.0 | 7.9401 |
| MLP_S | c1234 | 34.8465 | 0.1883 | 59868.5 | 7.5713 |
| MLP_S | inference | 4.4114 | 0.0275 | 30476.0 | 1.0 |
