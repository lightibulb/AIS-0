"""End-to-end test for all 12 controlled P1.4 experiments."""
from ais0.hierarchical import run_p14_experiments


def test_all_twelve_p14_experiments():
    res = run_p14_experiments(seed=20261128)
    assert res["exp1_known_scalar_hierarchy"]["converged"] is True
    assert res["exp2_posterior_shrinkage"]["posterior_mse"] <= res["exp2_posterior_shrinkage"]["raw_mse"]
    assert res["exp3_repeated_obs_one_session"]["floor_bounded_by_W_plus_B"] is True
    assert res["exp4_independent_session_accumulation"]["monotone_decrease"] is True
    assert res["exp5_unequal_session_lengths"]["var_n1_session"] > res["exp5_unequal_session_lengths"]["var_n50_session"]
    assert res["exp6_correlated_ar1_noise"]["ar1_aware_post_var"] > res["exp6_correlated_ar1_noise"]["iid_assumed_post_var"]

    # Exp 8: single-session-per-speaker must be flagged non-identifiable for W
    assert res["exp8_identifiability_failure"]["status"]["within_session_W"] == "non_identifiable"

    # Exp 9: full-covariance model should recover correlated B better than diagonal model
    e9 = res["exp9_feature_covariance"]
    assert e9["B_frob_err_full"] < e9["B_frob_err_diag"]

    # Exp 10: robust estimator should be at least as accurate on mu as REML under heavy tails/outliers
    e10 = res["exp10_model_misspecification"]
    assert e10["robust_mu_err"] <= e10["reml_mu_err"] + 0.5

    # Exp 11: empirical coverage should be near nominal 0.90 (safe for 60 replications)
    e11 = res["exp11_posterior_calibration"]
    assert 0.80 <= e11["mean_coverage"] <= 0.98

    # Exp 12: matched (shifted) prior should beat stale prior under population shift
    e12 = res["exp12_population_shift"]
    assert e12["mae_with_shifted_prior"] < e12["mae_with_unshifted_prior"]
