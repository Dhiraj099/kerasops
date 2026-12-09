| Split | Tasks | base pass@1 | r1 pass@1 |
|---|---:|---:|---:|
| eval_queue_clean (headline) | 32 | 0/32 = 0.0% | 4/32 = 12.5% |
| eval_queue_exposed | 4 | 0/4 = 0.0% | 0/4 = 0.0% |
| eval_queue (all) | 36 | 0/36 = 0.0% | 4/36 = 11.1% |
| eval_recent_gold | 17 | 1/17 = 5.9% | 3/17 = 17.6% |
| all Keras ops (53) | 53 | 1/53 = 1.9% | 7/53 = 13.2% |
| eval_heldout (synthetic) | 128 | 0/128 = 0.0% | 87/128 = 68.0% |

| Failure cause (all Keras ops) | base | r1 |
|---|---:|---:|
| passed | 1 | 7 |
| invented API path | 16 | 5 |
| forbidden import | 13 | 0 |
| cut off (rambling) | 21 | 0 |
| undefined name | 0 | 0 |
| contract (Gate 1) | 0 | 1 |
| wrong logic | 2 | 40 |

Tasks solved by r1 but not base: 93 (aerodynamic_drag_force, aliased_frequency, am_waveform, antoine_water_vapor_pressure, arrhenius_rate_ratio, barometric_pressure, bateman_oral_concentration, bayes_posterior_probability, bazett_corrected_qt, beer_lambert_transmittance, beta_distribution_variance, bose_einstein_occupancy, butterworth_attenuation_db, cagr_five_years, catenary_sag, cdist, circular_segment_area, competitive_inhibition_rate, compton_scattered_energy, continuous_discount_factor, decibel_to_amplitude, divide_no_nan, doppler_observed_frequency, effective_annual_rate_monthly, einstein_heat_capacity_ratio, empty_like, fabry_perot_transmission, fermi_dirac_occupancy, fisher_real_rate, free_space_path_loss_db, fresnel_normal_reflectance, ghk_flux_factor, gompertz_growth, haploid_selection_frequency, henderson_hasselbalch_ph, herd_immunity_threshold, hill_occupancy, kinetic_energy, lc_resonant_frequency, linear_chirp, logistic_population, lognormal_mean, lognormal_variance, lorentz_gamma_from_beta, lotka_volterra_prey_rate, macaulay_duration, mach_cone_half_angle, magnus_dew_point, malus_transmitted_intensity, mel_to_khz, michaelis_menten_rate, monthly_compound_growth, nernst_potential_mv, net_present_value, newton_cooling_temperature, normal_shock_downstream_mach, normalized_difference_vegetation_index, otto_cycle_efficiency, planck_spectral_shape, poiseuille_flow_rate, pre_emphasis_filter, probability_to_odds, projectile_range, quadratic_drag_fall_speed, radiocarbon_age, rc_charge_fraction, relativistic_doppler_factor, relativistic_velocity_addition, rgb_to_grayscale, ricker_wavelet, rsqrt, rydberg_wavenumber, sawtooth_wave, schwarzschild_time_dilation, second_order_concentration, series_rlc_phase, shannon_capacity_from_snr_db, shockley_diode_current, shoelace_polygon_area, sinc, snell_refraction_angle, sortino_ratio, sound_pressure_level_db, speed_of_sound_air, spheroid_surface_area, tetens_vapor_pressure, thermistor_temperature, total_harmonic_distortion, triangle_wave, tsiolkovsky_delta_v, vibration_transmissibility, weibull_survival, wilson_lower_bound)
