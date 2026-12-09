"""Held-out EVALUATION catalog (never used for training): applied science and engineering formulas.

Physics, chemistry, finance, statistics, signal processing, geometry and biology formulas written as
Keras 3 backend-agnostic `_<name>()` helpers. Same task dict format as synth_catalog_seed.py; verified
with synth_build.py (5 gates on numpy, jax, mlx, openvino). About 30% of the tasks have singular points
that need double-`where` guards. Names and functions avoid every training op (sft_full_v2 + synth
catalogs), every eval op and near-duplicate in synth_build.BANNED, and every public keras.ops name.
Non-tensor constants are fixed in the formula (documented in each docstring) or keyword defaults.
"""

TASKS = [
    dict(
        name='lorentz_gamma_from_beta', module='numpy', signature='beta', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Lorentz factor `gamma = 1 / sqrt(1 - beta**2)` for a speed given as a fraction `beta = v / c` of the speed of light (`|beta| < 1`).\n\nArguments:\n    beta: Speed as a fraction of the speed of light.\n\nReturns:\n    Output tensor.',
        ref='1.0 / np.sqrt(1.0 - np.square(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `beta`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: `1 - beta**2` formed as `(1 - beta) * (1 + beta)` to limit cancellation near |beta| = 1.\n- Elementwise; no singular point inside |beta| < 1.',
        code='''def _lorentz_gamma_from_beta(beta):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lorentz_gamma_from_beta"):
        return backend.ops.numpy.lorentz_gamma_from_beta(beta)
    beta = backend.ops.convert_to_tensor(beta)
    dtype = dtypes.promote_to_float_dtype(beta.dtype)
    beta = backend.ops.cast(beta, dtype)
    one_minus_b2 = backend.ops.numpy.multiply(backend.ops.numpy.subtract(1.0, beta), backend.ops.numpy.add(1.0, beta))
    return backend.ops.numpy.divide(1.0, backend.ops.numpy.sqrt(one_minus_b2))''',
    ),
    dict(
        name='relativistic_velocity_addition', module='numpy', signature='u, v', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Relativistic composition of two collinear velocities given as fractions of the speed of light: `(u + v) / (1 + u * v)`.\n\nArguments:\n    u: First velocity as a fraction of c.\n    v: Second velocity as a fraction of c.\n\nReturns:\n    Output tensor.',
        ref='(x + y) / (1.0 + x * y)',
        spec='- Dtype: `dtypes.result_type(u, v)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; the denominator stays positive for |u|, |v| < 1.',
        code='''def _relativistic_velocity_addition(u, v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "relativistic_velocity_addition"):
        return backend.ops.numpy.relativistic_velocity_addition(u, v)
    u = backend.ops.convert_to_tensor(u)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(u.dtype, v.dtype))
    u = backend.ops.cast(u, dtype)
    v = backend.ops.cast(v, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.add(u, v), backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(u, v)))''',
    ),
    dict(
        name='relativistic_doppler_factor', module='numpy', signature='beta', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Relativistic longitudinal Doppler factor `sqrt((1 + beta) / (1 - beta))` for a source receding at `beta = v / c` (`|beta| < 1`); multiply an emitted wavelength by it to get the observed wavelength.\n\nArguments:\n    beta: Recession speed as a fraction of the speed of light.\n\nReturns:\n    Output tensor.',
        ref='np.sqrt((1.0 + x) / (1.0 - x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `beta`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; the ratio is positive for |beta| < 1, so sqrt is smooth.',
        code='''def _relativistic_doppler_factor(beta):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "relativistic_doppler_factor"):
        return backend.ops.numpy.relativistic_doppler_factor(beta)
    beta = backend.ops.convert_to_tensor(beta)
    dtype = dtypes.promote_to_float_dtype(beta.dtype)
    beta = backend.ops.cast(beta, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(backend.ops.numpy.add(1.0, beta), backend.ops.numpy.subtract(1.0, beta)))''',
    ),
    dict(
        name='doppler_observed_frequency', module='numpy', signature='source_frequency, source_speed', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Frequency heard by a stationary observer from a sound source moving toward them at `source_speed` (m/s) through air with sound speed 343 m/s: `f * 343 / (343 - v)`. A negative `source_speed` means the source moves away.\n\nArguments:\n    source_frequency: Emitted frequency (Hz).\n    source_speed: Source speed toward the observer (m/s).\n\nReturns:\n    Output tensor.',
        ref='x * 343.0 / (343.0 - y)',
        spec='- Dtype: `dtypes.result_type(source_frequency, source_speed)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; subsonic speeds keep the denominator positive.',
        code='''def _doppler_observed_frequency(source_frequency, source_speed):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "doppler_observed_frequency"):
        return backend.ops.numpy.doppler_observed_frequency(source_frequency, source_speed)
    source_frequency = backend.ops.convert_to_tensor(source_frequency)
    source_speed = backend.ops.convert_to_tensor(source_speed)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(source_frequency.dtype, source_speed.dtype))
    source_frequency = backend.ops.cast(source_frequency, dtype)
    source_speed = backend.ops.cast(source_speed, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(source_frequency, 343.0), backend.ops.numpy.subtract(343.0, source_speed))''',
    ),
    dict(
        name='underdamped_free_response', module='numpy', signature='t', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Displacement of an underdamped oscillator released from unit displacement at rest, with natural frequency `omega0 = 2` rad/s and damping ratio `zeta = 0.1`: `exp(-zeta * omega0 * t) * (cos(wd * t) + zeta * omega0 / wd * sin(wd * t))`, `wd = omega0 * sqrt(1 - zeta**2)`.\n\nArguments:\n    t: Time since release (s).\n\nReturns:\n    Output tensor.',
        ref='np.exp(-0.2 * x) * (np.cos(1.98997487421324 * x) + 0.10050378152592121 * np.sin(1.98997487421324 * x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `t`: ints -> floatx, float16/bfloat16/float64 kept.\n- Constants: `zeta * omega0 = 0.2`, `wd = 1.98997487421324`, `zeta * omega0 / wd = 0.10050378152592121`.\n- Elementwise; smooth everywhere.',
        code='''def _underdamped_free_response(t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "underdamped_free_response"):
        return backend.ops.numpy.underdamped_free_response(t)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(t.dtype)
    t = backend.ops.cast(t, dtype)
    phase = backend.ops.numpy.multiply(t, 1.98997487421324)
    envelope = backend.ops.numpy.exp(backend.ops.numpy.multiply(t, -0.2))
    return backend.ops.numpy.multiply(envelope, backend.ops.numpy.add(backend.ops.numpy.cos(phase), backend.ops.numpy.multiply(0.10050378152592121, backend.ops.numpy.sin(phase))))''',
    ),
    dict(
        name='rc_charge_fraction', module='numpy', signature='t, tau', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Fraction of the supply voltage reached by a charging RC circuit after time `t` with time constant `tau`: `1 - exp(-t / tau)`.\n\nArguments:\n    t: Elapsed time.\n    tau: RC time constant (> 0).\n\nReturns:\n    Output tensor.',
        ref='-np.expm1(-x / y)',
        spec='- Dtype: `dtypes.result_type(t, tau)` promoted to float; inputs broadcast.\n- Accuracy: `-expm1(-t / tau)` instead of `1 - exp(...)` for small `t / tau`.',
        code='''def _rc_charge_fraction(t, tau):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rc_charge_fraction"):
        return backend.ops.numpy.rc_charge_fraction(t, tau)
    t = backend.ops.convert_to_tensor(t)
    tau = backend.ops.convert_to_tensor(tau)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t.dtype, tau.dtype))
    t = backend.ops.cast(t, dtype)
    tau = backend.ops.cast(tau, dtype)
    return backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(backend.ops.numpy.divide(t, tau))))''',
    ),
    dict(
        name='projectile_height', module='numpy', signature='launch_speed, t', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Height of a projectile launched straight up at `launch_speed` (m/s) after `t` seconds, with `g = 9.81 m/s^2` and no drag: `v0 * t - 0.5 * 9.81 * t**2`.\n\nArguments:\n    launch_speed: Initial upward speed (m/s).\n    t: Time since launch (s).\n\nReturns:\n    Output tensor.',
        ref='x * y - 4.905 * np.square(y)',
        spec='- Dtype: `dtypes.result_type(launch_speed, t)` promoted to float; inputs broadcast.\n- Elementwise polynomial with broadcasting.',
        code='''def _projectile_height(launch_speed, t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "projectile_height"):
        return backend.ops.numpy.projectile_height(launch_speed, t)
    launch_speed = backend.ops.convert_to_tensor(launch_speed)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(launch_speed.dtype, t.dtype))
    launch_speed = backend.ops.cast(launch_speed, dtype)
    t = backend.ops.cast(t, dtype)
    return backend.ops.numpy.subtract(backend.ops.numpy.multiply(launch_speed, t), backend.ops.numpy.multiply(4.905, backend.ops.numpy.square(t)))''',
    ),
    dict(
        name='projectile_range', module='numpy', signature='launch_speed, launch_angle', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Horizontal range of a projectile on flat ground, `v**2 * sin(2 * theta) / g`, with `g = 9.81 m/s^2`, launch angle in radians and no drag.\n\nArguments:\n    launch_speed: Launch speed (m/s).\n    launch_angle: Elevation angle (radians).\n\nReturns:\n    Output tensor.',
        ref='np.square(x) * np.sin(2.0 * y) / 9.81',
        spec='- Dtype: `dtypes.result_type(launch_speed, launch_angle)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _projectile_range(launch_speed, launch_angle):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "projectile_range"):
        return backend.ops.numpy.projectile_range(launch_speed, launch_angle)
    launch_speed = backend.ops.convert_to_tensor(launch_speed)
    launch_angle = backend.ops.convert_to_tensor(launch_angle)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(launch_speed.dtype, launch_angle.dtype))
    launch_speed = backend.ops.cast(launch_speed, dtype)
    launch_angle = backend.ops.cast(launch_angle, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.numpy.square(launch_speed), backend.ops.numpy.sin(backend.ops.numpy.multiply(2.0, launch_angle))), 9.81)''',
    ),
    dict(
        name='kinetic_energy', module='numpy', signature='mass, velocity', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Classical kinetic energy `0.5 * m * v**2`.\n\nArguments:\n    mass: Mass (kg).\n    velocity: Velocity (m/s).\n\nReturns:\n    Output tensor.',
        ref='0.5 * x * np.square(y)',
        spec='- Dtype: `dtypes.result_type(mass, velocity)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _kinetic_energy(mass, velocity):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kinetic_energy"):
        return backend.ops.numpy.kinetic_energy(mass, velocity)
    mass = backend.ops.convert_to_tensor(mass)
    velocity = backend.ops.convert_to_tensor(velocity)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mass.dtype, velocity.dtype))
    mass = backend.ops.cast(mass, dtype)
    velocity = backend.ops.cast(velocity, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(0.5, mass), backend.ops.numpy.square(velocity))''',
    ),
    dict(
        name='pendulum_period_ratio', module='numpy', signature='amplitude', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Large-amplitude pendulum period relative to the small-angle period `2 * pi * sqrt(L / g)`, from the series `1 + theta0**2 / 16 + 11 * theta0**4 / 3072 + 173 * theta0**6 / 737280` (amplitude in radians).\n\nArguments:\n    amplitude: Swing amplitude `theta0` (radians).\n\nReturns:\n    Output tensor.',
        ref='1.0 + np.square(x) / 16.0 + 11.0 * x**4 / 3072.0 + 173.0 * x**6 / 737280.0',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `amplitude`: ints -> floatx, float16/bfloat16/float64 kept.\n- Horner evaluation in `theta0**2`; elementwise polynomial.',
        code='''def _pendulum_period_ratio(amplitude):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pendulum_period_ratio"):
        return backend.ops.numpy.pendulum_period_ratio(amplitude)
    amplitude = backend.ops.convert_to_tensor(amplitude)
    dtype = dtypes.promote_to_float_dtype(amplitude.dtype)
    amplitude = backend.ops.cast(amplitude, dtype)
    s = backend.ops.numpy.square(amplitude)
    poly = backend.ops.numpy.add(11.0 / 3072.0, backend.ops.numpy.multiply(s, 173.0 / 737280.0))
    poly = backend.ops.numpy.add(1.0 / 16.0, backend.ops.numpy.multiply(s, poly))
    return backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(s, poly))''',
    ),
    dict(
        name='van_der_waals_pressure', module='numpy', signature='molar_volume, temperature', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Van der Waals pressure (bar) of carbon dioxide (`a = 3.640 L^2 bar / mol^2`, `b = 0.04267 L / mol`): `R * T / (Vm - b) - a / Vm**2` with `R = 0.08314462618 L bar / (K mol)`, `molar_volume` in L/mol and `temperature` in units of 100 K.\n\nArguments:\n    molar_volume: Molar volume `Vm` (L/mol, > b).\n    temperature: Temperature in units of 100 K.\n\nReturns:\n    Output tensor.',
        ref='8.314462618 * y / (x - 0.04267) - 3.640 / np.square(x)',
        spec='- Dtype: `dtypes.result_type(molar_volume, temperature)` promoted to float; inputs broadcast.\n- `R * 100 K = 8.314462618 L bar / mol` folds the temperature unit into one constant.\n- Elementwise with broadcasting; valid for `Vm > b`.',
        code='''def _van_der_waals_pressure(molar_volume, temperature):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "van_der_waals_pressure"):
        return backend.ops.numpy.van_der_waals_pressure(molar_volume, temperature)
    molar_volume = backend.ops.convert_to_tensor(molar_volume)
    temperature = backend.ops.convert_to_tensor(temperature)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(molar_volume.dtype, temperature.dtype))
    molar_volume = backend.ops.cast(molar_volume, dtype)
    temperature = backend.ops.cast(temperature, dtype)
    repulsive = backend.ops.numpy.divide(backend.ops.numpy.multiply(8.314462618, temperature), backend.ops.numpy.subtract(molar_volume, 0.04267))
    attractive = backend.ops.numpy.divide(3.640, backend.ops.numpy.square(molar_volume))
    return backend.ops.numpy.subtract(repulsive, attractive)''',
    ),
    dict(
        name='planck_spectral_shape', module='numpy', signature='x', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Dimensionless Planck spectrum `x**3 / (exp(x) - 1)` with `x = h * nu / (k * T) >= 0`; its limit `0` is returned at `x == 0`.\n\nArguments:\n    x: Reduced photon energy (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0, x**3 / np.expm1(np.where(x > 0, x, 1.0)), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: expm1 for the denominator.\n- Autodiff: double where (safe x = 1 at 0) so 0/0 never enters the graph; exact 0 at x == 0.',
        code='''def _planck_spectral_shape(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "planck_spectral_shape"):
        return backend.ops.numpy.planck_spectral_shape(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    positive = backend.ops.numpy.greater(x, 0)
    safe_x = backend.ops.numpy.where(positive, x, backend.ops.numpy.ones_like(x))
    value = backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.numpy.square(safe_x), safe_x), backend.ops.numpy.expm1(safe_x))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='bose_einstein_occupancy', module='numpy', signature='x', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Mean Bose-Einstein occupation number `1 / (exp(x) - 1)` with `x = (E - mu) / (k * T) >= 0`; `+inf` at `x == 0`.\n\nArguments:\n    x: Reduced energy above the chemical potential (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0, 1.0 / np.expm1(np.where(x > 0, x, 1.0)), np.inf)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: expm1 in the denominator.\n- Autodiff: double where so 1/0 never enters the graph; the divergent point returns +inf with zero gradient.',
        code='''def _bose_einstein_occupancy(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bose_einstein_occupancy"):
        return backend.ops.numpy.bose_einstein_occupancy(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    positive = backend.ops.numpy.greater(x, 0)
    safe_x = backend.ops.numpy.where(positive, x, backend.ops.numpy.ones_like(x))
    value = backend.ops.numpy.divide(1.0, backend.ops.numpy.expm1(safe_x))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.full_like(value, float("inf")))''',
    ),
    dict(
        name='fermi_dirac_occupancy', module='numpy', signature='energy, chemical_potential', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Fermi-Dirac occupation probability `1 / (exp((E - mu) / kT) + 1)` at thermal energy `kT = 0.5` (same units as `energy` and `chemical_potential`).\n\nArguments:\n    energy: State energy `E`.\n    chemical_potential: Chemical potential `mu`.\n\nReturns:\n    Output tensor.',
        ref='sp.special.expit((y - x) / 0.5)',
        spec='- Dtype: `dtypes.result_type(energy, chemical_potential)` promoted to float; inputs broadcast.\n- Stability: written as `sigmoid((mu - E) / kT)`, which never overflows.',
        code='''def _fermi_dirac_occupancy(energy, chemical_potential):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fermi_dirac_occupancy"):
        return backend.ops.numpy.fermi_dirac_occupancy(energy, chemical_potential)
    energy = backend.ops.convert_to_tensor(energy)
    chemical_potential = backend.ops.convert_to_tensor(chemical_potential)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(energy.dtype, chemical_potential.dtype))
    energy = backend.ops.cast(energy, dtype)
    chemical_potential = backend.ops.cast(chemical_potential, dtype)
    return backend.ops.nn.sigmoid(backend.ops.numpy.multiply(backend.ops.numpy.subtract(chemical_potential, energy), 2.0))''',
    ),
    dict(
        name='blackbody_exitance', module='numpy', signature='temperature_kk, emissivity', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Radiant exitance (W/m^2) of a grey body, `emissivity * sigma * T**4`, with Stefan-Boltzmann constant `sigma = 5.670374419e-8 W m^-2 K^-4` and `temperature_kk` in thousands of kelvin.\n\nArguments:\n    temperature_kk: Temperature in units of 1000 K.\n    emissivity: Emissivity in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='y * 5.670374419e4 * x**4',
        spec='- Dtype: `dtypes.result_type(temperature_kk, emissivity)` promoted to float; inputs broadcast.\n- `sigma * (1000 K)**4 = 5.670374419e4 W/m^2`; T**4 as square(square(T)).',
        code='''def _blackbody_exitance(temperature_kk, emissivity):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "blackbody_exitance"):
        return backend.ops.numpy.blackbody_exitance(temperature_kk, emissivity)
    temperature_kk = backend.ops.convert_to_tensor(temperature_kk)
    emissivity = backend.ops.convert_to_tensor(emissivity)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(temperature_kk.dtype, emissivity.dtype))
    temperature_kk = backend.ops.cast(temperature_kk, dtype)
    emissivity = backend.ops.cast(emissivity, dtype)
    t2 = backend.ops.numpy.square(temperature_kk)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(emissivity, 5.670374419e4), backend.ops.numpy.square(t2))''',
    ),
    dict(
        name='snell_refraction_angle', module='numpy', signature='incidence_angle', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring="Refraction angle (radians) of a ray passing from air (`n1 = 1.0`) into glass (`n2 = 1.5`) by Snell's law: `arcsin(n1 / n2 * sin(theta_i))`.\n\nArguments:\n    incidence_angle: Angle of incidence (radians).\n\nReturns:\n    Output tensor.",
        ref='np.arcsin(np.sin(x) / 1.5)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `incidence_angle`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; the arcsin argument stays within [-2/3, 2/3].',
        code='''def _snell_refraction_angle(incidence_angle):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "snell_refraction_angle"):
        return backend.ops.numpy.snell_refraction_angle(incidence_angle)
    incidence_angle = backend.ops.convert_to_tensor(incidence_angle)
    dtype = dtypes.promote_to_float_dtype(incidence_angle.dtype)
    incidence_angle = backend.ops.cast(incidence_angle, dtype)
    return backend.ops.numpy.arcsin(backend.ops.numpy.divide(backend.ops.numpy.sin(incidence_angle), 1.5))''',
    ),
    dict(
        name='fresnel_normal_reflectance', module='numpy', signature='n1, n2', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Fresnel power reflectance at normal incidence between media of refractive indices `n1` and `n2`: `((n1 - n2) / (n1 + n2))**2`.\n\nArguments:\n    n1: Refractive index of the first medium.\n    n2: Refractive index of the second medium.\n\nReturns:\n    Output tensor.',
        ref='np.square((x - y) / (x + y))',
        spec='- Dtype: `dtypes.result_type(n1, n2)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive indices keep the denominator positive.',
        code='''def _fresnel_normal_reflectance(n1, n2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fresnel_normal_reflectance"):
        return backend.ops.numpy.fresnel_normal_reflectance(n1, n2)
    n1 = backend.ops.convert_to_tensor(n1)
    n2 = backend.ops.convert_to_tensor(n2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(n1.dtype, n2.dtype))
    n1 = backend.ops.cast(n1, dtype)
    n2 = backend.ops.cast(n2, dtype)
    return backend.ops.numpy.square(backend.ops.numpy.divide(backend.ops.numpy.subtract(n1, n2), backend.ops.numpy.add(n1, n2)))''',
    ),
    dict(
        name='thin_lens_image_distance', module='numpy', signature='focal_length, object_distance', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Image distance from the thin-lens equation `1/f = 1/d_o + 1/d_i`: `f * d_o / (d_o - f)`. Negative values are virtual images; `+inf` is returned when the object sits at the focal point (`d_o == f`).\n\nArguments:\n    focal_length: Focal length `f`.\n    object_distance: Object distance `d_o`.\n\nReturns:\n    Output tensor.',
        ref='np.where(y == x, np.inf, x * y / np.where(y == x, 1.0, y - x))',
        spec='- Dtype: `dtypes.result_type(focal_length, object_distance)` promoted to float; inputs broadcast.\n- Autodiff: double where on `d_o == f` (safe denominator 1) so the divergent point has zero, not NaN, gradient.',
        code='''def _thin_lens_image_distance(focal_length, object_distance):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "thin_lens_image_distance"):
        return backend.ops.numpy.thin_lens_image_distance(focal_length, object_distance)
    focal_length = backend.ops.convert_to_tensor(focal_length)
    object_distance = backend.ops.convert_to_tensor(object_distance)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(focal_length.dtype, object_distance.dtype))
    focal_length = backend.ops.cast(focal_length, dtype)
    object_distance = backend.ops.cast(object_distance, dtype)
    denom = backend.ops.numpy.subtract(object_distance, focal_length)
    at_focus = backend.ops.numpy.equal(denom, 0)
    safe_denom = backend.ops.numpy.where(at_focus, backend.ops.numpy.ones_like(denom), denom)
    value = backend.ops.numpy.divide(backend.ops.numpy.multiply(focal_length, object_distance), safe_denom)
    return backend.ops.numpy.where(at_focus, backend.ops.numpy.full_like(value, float("inf")), value)''',
    ),
    dict(
        name='malus_transmitted_intensity', module='numpy', signature='intensity, polarizer_angle', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring="Intensity transmitted by a polarizer (Malus's law): `I0 * cos(theta)**2`.\n\nArguments:\n    intensity: Incident polarized intensity `I0`.\n    polarizer_angle: Angle between polarization and polarizer axis (radians).\n\nReturns:\n    Output tensor.",
        ref='x * np.square(np.cos(y))',
        spec='- Dtype: `dtypes.result_type(intensity, polarizer_angle)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _malus_transmitted_intensity(intensity, polarizer_angle):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "malus_transmitted_intensity"):
        return backend.ops.numpy.malus_transmitted_intensity(intensity, polarizer_angle)
    intensity = backend.ops.convert_to_tensor(intensity)
    polarizer_angle = backend.ops.convert_to_tensor(polarizer_angle)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(intensity.dtype, polarizer_angle.dtype))
    intensity = backend.ops.cast(intensity, dtype)
    polarizer_angle = backend.ops.cast(polarizer_angle, dtype)
    return backend.ops.numpy.multiply(intensity, backend.ops.numpy.square(backend.ops.numpy.cos(polarizer_angle)))''',
    ),
    dict(
        name='kepler_orbital_period', module='numpy', signature='semi_major_axis, star_mass', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring="Orbital period in years from Kepler's third law, `sqrt(a**3 / M)`, with `semi_major_axis` in AU and `star_mass` in solar masses (planet mass neglected).\n\nArguments:\n    semi_major_axis: Semi-major axis (AU).\n    star_mass: Central mass (solar masses, > 0).\n\nReturns:\n    Output tensor.",
        ref='np.sqrt(x**3 / y)',
        spec='- Dtype: `dtypes.result_type(semi_major_axis, star_mass)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive inputs keep sqrt smooth.',
        code='''def _kepler_orbital_period(semi_major_axis, star_mass):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kepler_orbital_period"):
        return backend.ops.numpy.kepler_orbital_period(semi_major_axis, star_mass)
    semi_major_axis = backend.ops.convert_to_tensor(semi_major_axis)
    star_mass = backend.ops.convert_to_tensor(star_mass)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(semi_major_axis.dtype, star_mass.dtype))
    semi_major_axis = backend.ops.cast(semi_major_axis, dtype)
    star_mass = backend.ops.cast(star_mass, dtype)
    a_cubed = backend.ops.numpy.multiply(backend.ops.numpy.square(semi_major_axis), semi_major_axis)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(a_cubed, star_mass))''',
    ),
    dict(
        name='schwarzschild_time_dilation', module='numpy', signature='radius_ratio', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Gravitational time-dilation factor `sqrt(1 - r_s / r)` of a static clock at `radius_ratio = r / r_s` outside a Schwarzschild black hole; `0` at or inside the horizon (`radius_ratio <= 1`).\n\nArguments:\n    radius_ratio: Radius in units of the Schwarzschild radius.\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 1.0, np.sqrt(1.0 - 1.0 / np.where(x > 1.0, x, 2.0)), 0.0)',
        spec="- Dtype: `dtypes.promote_to_float_dtype` on `radius_ratio`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: sqrt'(0) is infinite at the horizon; double where (safe r = 2) keeps gradients finite.",
        code='''def _schwarzschild_time_dilation(radius_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "schwarzschild_time_dilation"):
        return backend.ops.numpy.schwarzschild_time_dilation(radius_ratio)
    radius_ratio = backend.ops.convert_to_tensor(radius_ratio)
    dtype = dtypes.promote_to_float_dtype(radius_ratio.dtype)
    radius_ratio = backend.ops.cast(radius_ratio, dtype)
    outside = backend.ops.numpy.greater(radius_ratio, 1)
    safe_r = backend.ops.numpy.where(outside, radius_ratio, backend.ops.numpy.full_like(radius_ratio, 2.0))
    value = backend.ops.numpy.sqrt(backend.ops.numpy.subtract(1.0, backend.ops.numpy.divide(1.0, safe_r)))
    return backend.ops.numpy.where(outside, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='torricelli_efflux_speed', module='numpy', signature='height', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring="Torricelli's efflux speed `sqrt(2 * g * h)` (m/s) of liquid leaving an orifice `height` metres below the free surface, `g = 9.81 m/s^2`, for `height >= 0`; exactly `0` at `height == 0`.\n\nArguments:\n    height: Liquid head above the orifice (m, >= 0).\n\nReturns:\n    Output tensor.",
        ref='np.sqrt(19.62 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `height`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where around sqrt so the gradient at h = 0 is 0, not NaN.',
        code='''def _torricelli_efflux_speed(height):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "torricelli_efflux_speed"):
        return backend.ops.numpy.torricelli_efflux_speed(height)
    height = backend.ops.convert_to_tensor(height)
    dtype = dtypes.promote_to_float_dtype(height.dtype)
    height = backend.ops.cast(height, dtype)
    positive = backend.ops.numpy.greater(height, 0)
    safe_h = backend.ops.numpy.where(positive, height, backend.ops.numpy.ones_like(height))
    value = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(19.62, safe_h))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='aerodynamic_drag_force', module='numpy', signature='velocity', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Signed quadratic drag force (N) `0.5 * rho * Cd * A * v * |v|` on a sphere with `rho = 1.225 kg/m^3`, `Cd = 0.47` and `A = 0.5 m^2`; the sign follows `velocity`.\n\nArguments:\n    velocity: Velocity relative to the air (m/s).\n\nReturns:\n    Output tensor.',
        ref='0.1439375 * x * np.abs(x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `velocity`: ints -> floatx, float16/bfloat16/float64 kept.\n- `0.5 * 1.225 * 0.47 * 0.5 = 0.1439375`; `v * |v|` keeps the sign and is differentiable at 0.',
        code='''def _aerodynamic_drag_force(velocity):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "aerodynamic_drag_force"):
        return backend.ops.numpy.aerodynamic_drag_force(velocity)
    velocity = backend.ops.convert_to_tensor(velocity)
    dtype = dtypes.promote_to_float_dtype(velocity.dtype)
    velocity = backend.ops.cast(velocity, dtype)
    return backend.ops.numpy.multiply(0.1439375, backend.ops.numpy.multiply(velocity, backend.ops.numpy.abs(velocity)))''',
    ),
    dict(
        name='quadratic_drag_fall_speed', module='numpy', signature='t, terminal_velocity', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Speed of an object dropped from rest under quadratic air drag: `v_t * tanh(g * t / v_t)` with `g = 9.81 m/s^2`.\n\nArguments:\n    t: Time since release (s).\n    terminal_velocity: Terminal velocity `v_t` (m/s, > 0).\n\nReturns:\n    Output tensor.',
        ref='y * np.tanh(9.81 * x / y)',
        spec='- Dtype: `dtypes.result_type(t, terminal_velocity)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; tanh saturates without overflow.',
        code='''def _quadratic_drag_fall_speed(t, terminal_velocity):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "quadratic_drag_fall_speed"):
        return backend.ops.numpy.quadratic_drag_fall_speed(t, terminal_velocity)
    t = backend.ops.convert_to_tensor(t)
    terminal_velocity = backend.ops.convert_to_tensor(terminal_velocity)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t.dtype, terminal_velocity.dtype))
    t = backend.ops.cast(t, dtype)
    terminal_velocity = backend.ops.cast(terminal_velocity, dtype)
    return backend.ops.numpy.multiply(terminal_velocity, backend.ops.numpy.tanh(backend.ops.numpy.divide(backend.ops.numpy.multiply(9.81, t), terminal_velocity)))''',
    ),
    dict(
        name='vibration_transmissibility', module='numpy', signature='frequency_ratio, damping_ratio', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Force transmissibility of a damped vibration isolator: `sqrt((1 + (2 * zeta * r)**2) / ((1 - r**2)**2 + (2 * zeta * r)**2))` for frequency ratio `r` and damping ratio `zeta`.\n\nArguments:\n    frequency_ratio: Excitation over natural frequency `r`.\n    damping_ratio: Damping ratio `zeta` (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.sqrt((1.0 + (2.0 * y * x)**2) / ((1.0 - x**2)**2 + (2.0 * y * x)**2))',
        spec='- Dtype: `dtypes.result_type(frequency_ratio, damping_ratio)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; a positive damping term keeps the denominator positive.',
        code='''def _vibration_transmissibility(frequency_ratio, damping_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "vibration_transmissibility"):
        return backend.ops.numpy.vibration_transmissibility(frequency_ratio, damping_ratio)
    frequency_ratio = backend.ops.convert_to_tensor(frequency_ratio)
    damping_ratio = backend.ops.convert_to_tensor(damping_ratio)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(frequency_ratio.dtype, damping_ratio.dtype))
    frequency_ratio = backend.ops.cast(frequency_ratio, dtype)
    damping_ratio = backend.ops.cast(damping_ratio, dtype)
    r2 = backend.ops.numpy.square(frequency_ratio)
    damping_term = backend.ops.numpy.square(backend.ops.numpy.multiply(2.0, backend.ops.numpy.multiply(damping_ratio, frequency_ratio)))
    numerator = backend.ops.numpy.add(1.0, damping_term)
    denominator = backend.ops.numpy.add(backend.ops.numpy.square(backend.ops.numpy.subtract(1.0, r2)), damping_term)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(numerator, denominator))''',
    ),
    dict(
        name='lc_resonant_frequency', module='numpy', signature='inductance, capacitance', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Resonant frequency (Hz) of an LC circuit, `1 / (2 * pi * sqrt(L * C))`.\n\nArguments:\n    inductance: Inductance `L` (H, > 0).\n    capacitance: Capacitance `C` (F, > 0).\n\nReturns:\n    Output tensor.',
        ref='1.0 / (2.0 * np.pi * np.sqrt(x * y))',
        spec='- Dtype: `dtypes.result_type(inductance, capacitance)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive inputs keep sqrt and the division finite.',
        code='''def _lc_resonant_frequency(inductance, capacitance):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lc_resonant_frequency"):
        return backend.ops.numpy.lc_resonant_frequency(inductance, capacitance)
    inductance = backend.ops.convert_to_tensor(inductance)
    capacitance = backend.ops.convert_to_tensor(capacitance)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(inductance.dtype, capacitance.dtype))
    inductance = backend.ops.cast(inductance, dtype)
    capacitance = backend.ops.cast(capacitance, dtype)
    return backend.ops.numpy.divide(1.0, backend.ops.numpy.multiply(2.0 * python_math.pi, backend.ops.numpy.sqrt(backend.ops.numpy.multiply(inductance, capacitance))))''',
    ),
    dict(
        name='waveform_crest_factor', module='numpy', signature='x, axis=-1', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Crest factor of a waveform along `axis`: peak magnitude over RMS value, `max(|x|) / sqrt(mean(x**2))`. Slices that are all zero give `0`.\n\nArguments:\n    x: Waveform samples.\n    axis: Axis holding the samples (default: last).\n\nReturns:\n    Output tensor.',
        ref='(lambda p, m: np.where(m == 0, 0.0, p / np.sqrt(np.where(m == 0, 1.0, m))))(np.max(np.abs(x), axis=-1), np.mean(np.square(x), axis=-1))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Reductions via backend max/mean with `axis` passed through.\n- Autodiff: double where on a zero mean square (safe value 1) so sqrt and the division stay finite.',
        code='''def _waveform_crest_factor(x, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "waveform_crest_factor"):
        return backend.ops.numpy.waveform_crest_factor(x, axis=axis)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    peak = backend.ops.numpy.max(backend.ops.numpy.abs(x), axis=axis)
    mean_square = backend.ops.numpy.mean(backend.ops.numpy.square(x), axis=axis)
    is_zero = backend.ops.numpy.equal(mean_square, 0)
    safe_ms = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(mean_square), mean_square)
    value = backend.ops.numpy.divide(peak, backend.ops.numpy.sqrt(safe_ms))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='sound_pressure_level_db', module='numpy', signature='pressure', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Sound pressure level in dB re 20 uPa: `20 * log10(p / 2e-5)` for an RMS `pressure` in pascals (`>= 0`); `-inf` at `pressure == 0`.\n\nArguments:\n    pressure: RMS sound pressure (Pa, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0, 20.0 * np.log10(np.where(x > 0, x, 1.0) / 2e-5), -np.inf)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `pressure`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where so log10(0) never enters the graph; the zero-pressure limit -inf has zero gradient.',
        code='''def _sound_pressure_level_db(pressure):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sound_pressure_level_db"):
        return backend.ops.numpy.sound_pressure_level_db(pressure)
    pressure = backend.ops.convert_to_tensor(pressure)
    dtype = dtypes.promote_to_float_dtype(pressure.dtype)
    pressure = backend.ops.cast(pressure, dtype)
    positive = backend.ops.numpy.greater(pressure, 0)
    safe_p = backend.ops.numpy.where(positive, pressure, backend.ops.numpy.ones_like(pressure))
    value = backend.ops.numpy.multiply(20.0, backend.ops.numpy.log10(backend.ops.numpy.divide(safe_p, 2e-5)))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.full_like(value, -float("inf")))''',
    ),
    dict(
        name='decibel_to_amplitude', module='numpy', signature='level_db', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Convert a level in decibels to an amplitude (field) ratio: `10**(level_db / 20)`.\n\nArguments:\n    level_db: Level in dB.\n\nReturns:\n    Output tensor.',
        ref='np.power(10.0, x / 20.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `level_db`: ints -> floatx, float16/bfloat16/float64 kept.\n- `10**(x / 20)` as `exp(x * ln(10) / 20)`; elementwise.',
        code='''def _decibel_to_amplitude(level_db):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "decibel_to_amplitude"):
        return backend.ops.numpy.decibel_to_amplitude(level_db)
    level_db = backend.ops.convert_to_tensor(level_db)
    dtype = dtypes.promote_to_float_dtype(level_db.dtype)
    level_db = backend.ops.cast(level_db, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(level_db, python_math.log(10.0) / 20.0))''',
    ),
    dict(
        name='khz_to_mel', module='numpy', signature='frequency_khz', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring="Convert a frequency in kHz to the mel scale (O'Shaughnessy): `2595 * log10(1 + f_hz / 700)` with `f_hz = 1000 * frequency_khz`.\n\nArguments:\n    frequency_khz: Frequency (kHz, >= 0).\n\nReturns:\n    Output tensor.",
        ref='2595.0 * np.log10(1.0 + x / 0.7)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `frequency_khz`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: log1p for low frequencies; `log10(v) = ln(v) / ln(10)`.',
        code='''def _khz_to_mel(frequency_khz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "khz_to_mel"):
        return backend.ops.numpy.khz_to_mel(frequency_khz)
    frequency_khz = backend.ops.convert_to_tensor(frequency_khz)
    dtype = dtypes.promote_to_float_dtype(frequency_khz.dtype)
    frequency_khz = backend.ops.cast(frequency_khz, dtype)
    return backend.ops.numpy.multiply(2595.0 / python_math.log(10.0), backend.ops.numpy.log1p(backend.ops.numpy.divide(frequency_khz, 0.7)))''',
    ),
    dict(
        name='mel_to_khz', module='numpy', signature='mel_thousands', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Inverse mel scale: frequency in kHz of a pitch of `1000 * mel_thousands` mels, `0.7 * (10**(m / 2595) - 1)` with `m` in mels.\n\nArguments:\n    mel_thousands: Pitch in thousands of mels (>= 0).\n\nReturns:\n    Output tensor.',
        ref='0.7 * (np.power(10.0, x.astype(np.float64) * 1000.0 / 2595.0) - 1.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `mel_thousands`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: expm1 avoids cancellation in `10**t - 1` for small pitches.',
        code='''def _mel_to_khz(mel_thousands):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mel_to_khz"):
        return backend.ops.numpy.mel_to_khz(mel_thousands)
    mel_thousands = backend.ops.convert_to_tensor(mel_thousands)
    dtype = dtypes.promote_to_float_dtype(mel_thousands.dtype)
    mel_thousands = backend.ops.cast(mel_thousands, dtype)
    return backend.ops.numpy.multiply(0.7, backend.ops.numpy.expm1(backend.ops.numpy.multiply(mel_thousands, 1000.0 * python_math.log(10.0) / 2595.0)))''',
    ),
    dict(
        name='khz_to_bark', module='numpy', signature='frequency_khz', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Critical-band rate in Bark (Traunmueller 1990): `26.81 * f / (1960 + f) - 0.53` with `f` in Hz (`f = 1000 * frequency_khz`).\n\nArguments:\n    frequency_khz: Frequency (kHz, >= 0).\n\nReturns:\n    Output tensor.',
        ref='26.81 * x / (1.96 + x) - 0.53',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `frequency_khz`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; the kHz form `26.81 * f / (1.96 + f) - 0.53` is identical.',
        code='''def _khz_to_bark(frequency_khz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "khz_to_bark"):
        return backend.ops.numpy.khz_to_bark(frequency_khz)
    frequency_khz = backend.ops.convert_to_tensor(frequency_khz)
    dtype = dtypes.promote_to_float_dtype(frequency_khz.dtype)
    frequency_khz = backend.ops.cast(frequency_khz, dtype)
    return backend.ops.numpy.subtract(backend.ops.numpy.divide(backend.ops.numpy.multiply(26.81, frequency_khz), backend.ops.numpy.add(frequency_khz, 1.96)), 0.53)''',
    ),
    dict(
        name='shannon_capacity_from_snr_db', module='numpy', signature='bandwidth, snr_db', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Shannon-Hartley channel capacity `B * log2(1 + SNR)` with the signal-to-noise ratio given in decibels (`SNR = 10**(snr_db / 10)`). The result has the units of `bandwidth` times bit (bit/s for Hz).\n\nArguments:\n    bandwidth: Channel bandwidth `B` (> 0).\n    snr_db: Signal-to-noise ratio (dB).\n\nReturns:\n    Output tensor.',
        ref='x * np.log2(1.0 + np.power(10.0, y / 10.0))',
        spec='- Dtype: `dtypes.result_type(bandwidth, snr_db)` promoted to float; inputs broadcast.\n- Accuracy: log1p for low SNR; `log2(v) = ln(v) / ln(2)`.',
        code='''def _shannon_capacity_from_snr_db(bandwidth, snr_db):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "shannon_capacity_from_snr_db"):
        return backend.ops.numpy.shannon_capacity_from_snr_db(bandwidth, snr_db)
    bandwidth = backend.ops.convert_to_tensor(bandwidth)
    snr_db = backend.ops.convert_to_tensor(snr_db)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(bandwidth.dtype, snr_db.dtype))
    bandwidth = backend.ops.cast(bandwidth, dtype)
    snr_db = backend.ops.cast(snr_db, dtype)
    snr = backend.ops.numpy.exp(backend.ops.numpy.multiply(snr_db, python_math.log(10.0) / 10.0))
    return backend.ops.numpy.multiply(bandwidth, backend.ops.numpy.divide(backend.ops.numpy.log1p(snr), python_math.log(2.0)))''',
    ),
    dict(
        name='mach_cone_half_angle', module='numpy', signature='mach_number', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Mach cone half-angle (radians) `arcsin(1 / M)` for supersonic flow (`M > 1`); `pi / 2` for `M <= 1`.\n\nArguments:\n    mach_number: Mach number `M` (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 1.0, np.arcsin(1.0 / np.where(x > 1.0, x, 2.0)), np.pi / 2.0)',
        spec="- Dtype: `dtypes.promote_to_float_dtype` on `mach_number`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: arcsin'(1) is infinite at M = 1; double where (safe M = 2) keeps gradients finite.",
        code='''def _mach_cone_half_angle(mach_number):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mach_cone_half_angle"):
        return backend.ops.numpy.mach_cone_half_angle(mach_number)
    mach_number = backend.ops.convert_to_tensor(mach_number)
    dtype = dtypes.promote_to_float_dtype(mach_number.dtype)
    mach_number = backend.ops.cast(mach_number, dtype)
    supersonic = backend.ops.numpy.greater(mach_number, 1)
    safe_m = backend.ops.numpy.where(supersonic, mach_number, backend.ops.numpy.full_like(mach_number, 2.0))
    value = backend.ops.numpy.arcsin(backend.ops.numpy.divide(1.0, safe_m))
    return backend.ops.numpy.where(supersonic, value, backend.ops.numpy.full_like(value, python_math.pi / 2.0))''',
    ),
    dict(
        name='isentropic_pressure_ratio', module='numpy', signature='mach_number', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Static-to-stagnation pressure ratio of isentropic air flow (`gamma = 1.4`): `(1 + (gamma - 1) / 2 * M**2)**(-gamma / (gamma - 1))`.\n\nArguments:\n    mach_number: Mach number `M`.\n\nReturns:\n    Output tensor.',
        ref='np.power(1.0 + 0.2 * np.square(x), -3.5)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `mach_number`: ints -> floatx, float16/bfloat16/float64 kept.\n- With gamma = 1.4: `(1 + 0.2 M**2)**-3.5`; the base is >= 1 so power is smooth.',
        code='''def _isentropic_pressure_ratio(mach_number):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "isentropic_pressure_ratio"):
        return backend.ops.numpy.isentropic_pressure_ratio(mach_number)
    mach_number = backend.ops.convert_to_tensor(mach_number)
    dtype = dtypes.promote_to_float_dtype(mach_number.dtype)
    mach_number = backend.ops.cast(mach_number, dtype)
    return backend.ops.numpy.power(backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.2, backend.ops.numpy.square(mach_number))), -3.5)''',
    ),
    dict(
        name='normal_shock_downstream_mach', module='numpy', signature='mach_number', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Mach number behind a normal shock in air (`gamma = 1.4`) for upstream Mach `M1 >= 1`: `sqrt((1 + 0.2 * M1**2) / (1.4 * M1**2 - 0.2))`.\n\nArguments:\n    mach_number: Upstream Mach number `M1` (>= 1).\n\nReturns:\n    Output tensor.',
        ref='np.sqrt((1.0 + 0.2 * np.square(x)) / (1.4 * np.square(x) - 0.2))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `mach_number`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; for M1 >= 1 the ratio is positive.',
        code='''def _normal_shock_downstream_mach(mach_number):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "normal_shock_downstream_mach"):
        return backend.ops.numpy.normal_shock_downstream_mach(mach_number)
    mach_number = backend.ops.convert_to_tensor(mach_number)
    dtype = dtypes.promote_to_float_dtype(mach_number.dtype)
    mach_number = backend.ops.cast(mach_number, dtype)
    m2 = backend.ops.numpy.square(mach_number)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.2, m2)), backend.ops.numpy.subtract(backend.ops.numpy.multiply(1.4, m2), 0.2)))''',
    ),
    dict(
        name='poiseuille_flow_rate', module='numpy', signature='radius, pressure_drop', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Volumetric flow rate (m^3/s) of laminar pipe flow by the Hagen-Poiseuille law, `pi * r**4 * dP / (8 * mu * L)`, for water (`mu = 1e-3 Pa s`) in a pipe of length `L = 1 m`.\n\nArguments:\n    radius: Pipe radius (m).\n    pressure_drop: Pressure drop `dP` (Pa).\n\nReturns:\n    Output tensor.',
        ref='np.pi * x**4 * y / 8e-3',
        spec='- Dtype: `dtypes.result_type(radius, pressure_drop)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; r**4 as square(square(r)).',
        code='''def _poiseuille_flow_rate(radius, pressure_drop):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "poiseuille_flow_rate"):
        return backend.ops.numpy.poiseuille_flow_rate(radius, pressure_drop)
    radius = backend.ops.convert_to_tensor(radius)
    pressure_drop = backend.ops.convert_to_tensor(pressure_drop)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(radius.dtype, pressure_drop.dtype))
    radius = backend.ops.cast(radius, dtype)
    pressure_drop = backend.ops.cast(pressure_drop, dtype)
    r4 = backend.ops.numpy.square(backend.ops.numpy.square(radius))
    return backend.ops.numpy.multiply(python_math.pi / 8e-3, backend.ops.numpy.multiply(r4, pressure_drop))''',
    ),
    dict(
        name='swamee_jain_friction', module='numpy', signature='reynolds_10k', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Darcy friction factor from the Swamee-Jain equation for relative roughness `eps / D = 1e-4`: `0.25 / log10(eps / (3.7 * D) + 5.74 / Re**0.9)**2`, with the Reynolds number given in units of 10,000 (`Re = 1e4 * reynolds_10k`).\n\nArguments:\n    reynolds_10k: Reynolds number divided by 10,000 (> 0).\n\nReturns:\n    Output tensor.',
        ref='0.25 / np.square(np.log10(1e-4 / 3.7 + 5.74 / np.power(1e4 * x, 0.9)))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `reynolds_10k`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; turbulent range keeps the log argument well inside (0, 1).',
        code='''def _swamee_jain_friction(reynolds_10k):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "swamee_jain_friction"):
        return backend.ops.numpy.swamee_jain_friction(reynolds_10k)
    reynolds_10k = backend.ops.convert_to_tensor(reynolds_10k)
    dtype = dtypes.promote_to_float_dtype(reynolds_10k.dtype)
    reynolds_10k = backend.ops.cast(reynolds_10k, dtype)
    re_term = backend.ops.numpy.divide(5.74, backend.ops.numpy.power(backend.ops.numpy.multiply(1e4, reynolds_10k), 0.9))
    log_term = backend.ops.numpy.log10(backend.ops.numpy.add(re_term, 1e-4 / 3.7))
    return backend.ops.numpy.divide(0.25, backend.ops.numpy.square(log_term))''',
    ),
    dict(
        name='newton_cooling_temperature', module='numpy', signature='t, cooling_constant', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring="Temperature (C) of a body cooling from 90 C in a 20 C room by Newton's law of cooling: `20 + 70 * exp(-k * t)`.\n\nArguments:\n    t: Elapsed time.\n    cooling_constant: Cooling constant `k` (1 / time).\n\nReturns:\n    Output tensor.",
        ref='20.0 + 70.0 * np.exp(-x * y)',
        spec='- Dtype: `dtypes.result_type(t, cooling_constant)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _newton_cooling_temperature(t, cooling_constant):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "newton_cooling_temperature"):
        return backend.ops.numpy.newton_cooling_temperature(t, cooling_constant)
    t = backend.ops.convert_to_tensor(t)
    cooling_constant = backend.ops.convert_to_tensor(cooling_constant)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t.dtype, cooling_constant.dtype))
    t = backend.ops.cast(t, dtype)
    cooling_constant = backend.ops.cast(cooling_constant, dtype)
    return backend.ops.numpy.add(20.0, backend.ops.numpy.multiply(70.0, backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.multiply(cooling_constant, t)))))''',
    ),
    dict(
        name='series_rlc_phase', module='numpy', signature='angular_frequency, resistance', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Impedance phase angle (radians) of a series RLC circuit with `L = 1 H` and `C = 1 F`: `arctan((w * L - 1 / (w * C)) / R)`.\n\nArguments:\n    angular_frequency: Angular frequency `w` (rad/s, > 0).\n    resistance: Resistance `R` (ohm, > 0).\n\nReturns:\n    Output tensor.',
        ref='np.arctan((x - 1.0 / x) / y)',
        spec='- Dtype: `dtypes.result_type(angular_frequency, resistance)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive inputs keep both divisions finite.',
        code='''def _series_rlc_phase(angular_frequency, resistance):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "series_rlc_phase"):
        return backend.ops.numpy.series_rlc_phase(angular_frequency, resistance)
    angular_frequency = backend.ops.convert_to_tensor(angular_frequency)
    resistance = backend.ops.convert_to_tensor(resistance)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(angular_frequency.dtype, resistance.dtype))
    angular_frequency = backend.ops.cast(angular_frequency, dtype)
    resistance = backend.ops.cast(resistance, dtype)
    reactance = backend.ops.numpy.subtract(angular_frequency, backend.ops.numpy.divide(1.0, angular_frequency))
    return backend.ops.numpy.arctan(backend.ops.numpy.divide(reactance, resistance))''',
    ),
    dict(
        name='shockley_diode_current', module='numpy', signature='voltage', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Diode current (A) from the Shockley equation `Is * (exp(V / (n * V_T)) - 1)` with saturation current `Is = 1e-12 A`, ideality factor `n = 1.5` and thermal voltage `V_T = 0.025852 V`.\n\nArguments:\n    voltage: Forward bias voltage (V).\n\nReturns:\n    Output tensor.',
        ref='1e-12 * np.expm1(x / 0.038778)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `voltage`: ints -> floatx, float16/bfloat16/float64 kept.\n- `n * V_T = 0.038778 V`; expm1 keeps reverse-bias currents accurate.',
        code='''def _shockley_diode_current(voltage):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "shockley_diode_current"):
        return backend.ops.numpy.shockley_diode_current(voltage)
    voltage = backend.ops.convert_to_tensor(voltage)
    dtype = dtypes.promote_to_float_dtype(voltage.dtype)
    voltage = backend.ops.cast(voltage, dtype)
    return backend.ops.numpy.multiply(1e-12, backend.ops.numpy.expm1(backend.ops.numpy.divide(voltage, 0.038778)))''',
    ),
    dict(
        name='thermistor_temperature', module='numpy', signature='resistance_ratio', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Temperature (K) of an NTC thermistor from its resistance relative to the 25 C value, by the beta equation with `B = 3950 K`: `1 / (1 / 298.15 + ln(R / R0) / B)`.\n\nArguments:\n    resistance_ratio: Resistance over the 25 C resistance `R / R0` (> 0).\n\nReturns:\n    Output tensor.',
        ref='1.0 / (1.0 / 298.15 + np.log(x) / 3950.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `resistance_ratio`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; valid while the denominator stays positive.',
        code='''def _thermistor_temperature(resistance_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "thermistor_temperature"):
        return backend.ops.numpy.thermistor_temperature(resistance_ratio)
    resistance_ratio = backend.ops.convert_to_tensor(resistance_ratio)
    dtype = dtypes.promote_to_float_dtype(resistance_ratio.dtype)
    resistance_ratio = backend.ops.cast(resistance_ratio, dtype)
    return backend.ops.numpy.divide(1.0, backend.ops.numpy.add(1.0 / 298.15, backend.ops.numpy.divide(backend.ops.numpy.log(resistance_ratio), 3950.0)))''',
    ),
    dict(
        name='fabry_perot_transmission', module='numpy', signature='round_trip_phase', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Transmission of a lossless Fabry-Perot etalon (Airy function) with coefficient of finesse `F = 10`: `1 / (1 + F * sin(delta / 2)**2)`.\n\nArguments:\n    round_trip_phase: Round-trip phase `delta` (radians).\n\nReturns:\n    Output tensor.',
        ref='1.0 / (1.0 + 10.0 * np.square(np.sin(0.5 * x)))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `round_trip_phase`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; the denominator is >= 1.',
        code='''def _fabry_perot_transmission(round_trip_phase):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fabry_perot_transmission"):
        return backend.ops.numpy.fabry_perot_transmission(round_trip_phase)
    round_trip_phase = backend.ops.convert_to_tensor(round_trip_phase)
    dtype = dtypes.promote_to_float_dtype(round_trip_phase.dtype)
    round_trip_phase = backend.ops.cast(round_trip_phase, dtype)
    return backend.ops.numpy.divide(1.0, backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(10.0, backend.ops.numpy.square(backend.ops.numpy.sin(backend.ops.numpy.multiply(0.5, round_trip_phase))))))''',
    ),
    dict(
        name='log_decrement_from_damping', module='numpy', signature='damping_ratio', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Logarithmic decrement of a free underdamped oscillation, `2 * pi * zeta / sqrt(1 - zeta**2)`, for damping ratio `0 <= zeta < 1`.\n\nArguments:\n    damping_ratio: Damping ratio `zeta` in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='2.0 * np.pi * x / np.sqrt(1.0 - np.square(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `damping_ratio`: ints -> floatx, float16/bfloat16/float64 kept.\n- `1 - zeta**2` as `(1 - zeta) * (1 + zeta)`; finite for zeta < 1.',
        code='''def _log_decrement_from_damping(damping_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "log_decrement_from_damping"):
        return backend.ops.numpy.log_decrement_from_damping(damping_ratio)
    damping_ratio = backend.ops.convert_to_tensor(damping_ratio)
    dtype = dtypes.promote_to_float_dtype(damping_ratio.dtype)
    damping_ratio = backend.ops.cast(damping_ratio, dtype)
    root = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(backend.ops.numpy.subtract(1.0, damping_ratio), backend.ops.numpy.add(1.0, damping_ratio)))
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(2.0 * python_math.pi, damping_ratio), root)''',
    ),
    dict(
        name='tsiolkovsky_delta_v', module='numpy', signature='initial_mass, final_mass', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Rocket delta-v (km/s) from the Tsiolkovsky equation `v_e * ln(m0 / mf)` with exhaust velocity `v_e = 3 km/s`.\n\nArguments:\n    initial_mass: Initial (wet) mass `m0` (> 0).\n    final_mass: Final (dry) mass `mf` (> 0).\n\nReturns:\n    Output tensor.',
        ref='3.0 * np.log(x / y)',
        spec='- Dtype: `dtypes.result_type(initial_mass, final_mass)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _tsiolkovsky_delta_v(initial_mass, final_mass):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tsiolkovsky_delta_v"):
        return backend.ops.numpy.tsiolkovsky_delta_v(initial_mass, final_mass)
    initial_mass = backend.ops.convert_to_tensor(initial_mass)
    final_mass = backend.ops.convert_to_tensor(final_mass)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(initial_mass.dtype, final_mass.dtype))
    initial_mass = backend.ops.cast(initial_mass, dtype)
    final_mass = backend.ops.cast(final_mass, dtype)
    return backend.ops.numpy.multiply(3.0, backend.ops.numpy.log(backend.ops.numpy.divide(initial_mass, final_mass)))''',
    ),
    dict(
        name='compton_scattered_energy', module='numpy', signature='photon_energy, scattering_angle', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Energy of a Compton-scattered photon, `E / (1 + E * (1 - cos(theta)))`, with photon energy in units of the electron rest energy (511 keV).\n\nArguments:\n    photon_energy: Incident photon energy over `m_e c**2` (> 0).\n    scattering_angle: Scattering angle (radians).\n\nReturns:\n    Output tensor.',
        ref='x / (1.0 + x * (1.0 - np.cos(y)))',
        spec='- Dtype: `dtypes.result_type(photon_energy, scattering_angle)` promoted to float; inputs broadcast.\n- Accuracy: `1 - cos(theta)` as `2 * sin(theta / 2)**2`; the denominator is >= 1.',
        code='''def _compton_scattered_energy(photon_energy, scattering_angle):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "compton_scattered_energy"):
        return backend.ops.numpy.compton_scattered_energy(photon_energy, scattering_angle)
    photon_energy = backend.ops.convert_to_tensor(photon_energy)
    scattering_angle = backend.ops.convert_to_tensor(scattering_angle)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(photon_energy.dtype, scattering_angle.dtype))
    photon_energy = backend.ops.cast(photon_energy, dtype)
    scattering_angle = backend.ops.cast(scattering_angle, dtype)
    one_minus_cos = backend.ops.numpy.multiply(2.0, backend.ops.numpy.square(backend.ops.numpy.sin(backend.ops.numpy.multiply(0.5, scattering_angle))))
    return backend.ops.numpy.divide(photon_energy, backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(photon_energy, one_minus_cos)))''',
    ),
    dict(
        name='rydberg_wavenumber', module='numpy', signature='lower_level, upper_level', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Hydrogen transition wavenumber (1/um) from the Rydberg formula `R * (1 / n1**2 - 1 / n2**2)` with `R = 10.973731568 / um` (negative when `n2 < n1`).\n\nArguments:\n    lower_level: Principal quantum number `n1` (> 0).\n    upper_level: Principal quantum number `n2` (> 0).\n\nReturns:\n    Output tensor.',
        ref='10.973731568 * (1.0 / np.square(x) - 1.0 / np.square(y))',
        spec='- Dtype: `dtypes.result_type(lower_level, upper_level)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive levels keep the divisions finite.',
        code='''def _rydberg_wavenumber(lower_level, upper_level):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rydberg_wavenumber"):
        return backend.ops.numpy.rydberg_wavenumber(lower_level, upper_level)
    lower_level = backend.ops.convert_to_tensor(lower_level)
    upper_level = backend.ops.convert_to_tensor(upper_level)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(lower_level.dtype, upper_level.dtype))
    lower_level = backend.ops.cast(lower_level, dtype)
    upper_level = backend.ops.cast(upper_level, dtype)
    inv_lower = backend.ops.numpy.divide(1.0, backend.ops.numpy.square(lower_level))
    inv_upper = backend.ops.numpy.divide(1.0, backend.ops.numpy.square(upper_level))
    return backend.ops.numpy.multiply(10.973731568, backend.ops.numpy.subtract(inv_lower, inv_upper))''',
    ),
    dict(
        name='hohmann_transfer_delta_v', module='numpy', signature='inner_radius, outer_radius', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Total delta-v of a Hohmann transfer between circular orbits of radii `r1` and `r2` in canonical units (`mu = 1`): `|sqrt(1 / r1) * (sqrt(2 * r2 / (r1 + r2)) - 1)| + |sqrt(1 / r2) * (1 - sqrt(2 * r1 / (r1 + r2)))|`.\n\nArguments:\n    inner_radius: Radius `r1` of the first orbit (> 0).\n    outer_radius: Radius `r2` of the second orbit (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.abs(np.sqrt(1.0 / x) * (np.sqrt(2.0 * y / (x + y)) - 1.0)) + np.abs(np.sqrt(1.0 / y) * (1.0 - np.sqrt(2.0 * x / (x + y))))',
        spec='- Dtype: `dtypes.result_type(inner_radius, outer_radius)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; all sqrt arguments are positive for positive radii.',
        code='''def _hohmann_transfer_delta_v(inner_radius, outer_radius):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hohmann_transfer_delta_v"):
        return backend.ops.numpy.hohmann_transfer_delta_v(inner_radius, outer_radius)
    inner_radius = backend.ops.convert_to_tensor(inner_radius)
    outer_radius = backend.ops.convert_to_tensor(outer_radius)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(inner_radius.dtype, outer_radius.dtype))
    inner_radius = backend.ops.cast(inner_radius, dtype)
    outer_radius = backend.ops.cast(outer_radius, dtype)
    total = backend.ops.numpy.add(inner_radius, outer_radius)
    burn1 = backend.ops.numpy.multiply(backend.ops.numpy.sqrt(backend.ops.numpy.divide(1.0, inner_radius)),
                       backend.ops.numpy.subtract(backend.ops.numpy.sqrt(backend.ops.numpy.divide(backend.ops.numpy.multiply(2.0, outer_radius), total)), 1.0))
    burn2 = backend.ops.numpy.multiply(backend.ops.numpy.sqrt(backend.ops.numpy.divide(1.0, outer_radius)),
                       backend.ops.numpy.subtract(1.0, backend.ops.numpy.sqrt(backend.ops.numpy.divide(backend.ops.numpy.multiply(2.0, inner_radius), total))))
    return backend.ops.numpy.add(backend.ops.numpy.abs(burn1), backend.ops.numpy.abs(burn2))''',
    ),
    dict(
        name='otto_cycle_efficiency', module='numpy', signature='compression_ratio', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Ideal Otto-cycle thermal efficiency `1 - r**(1 - gamma)` for compression ratio `r >= 1` and `gamma = 1.4`.\n\nArguments:\n    compression_ratio: Compression ratio `r` (> 0).\n\nReturns:\n    Output tensor.',
        ref='1.0 - np.power(x, -0.4)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `compression_ratio`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; positive base keeps the fractional power smooth.',
        code='''def _otto_cycle_efficiency(compression_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "otto_cycle_efficiency"):
        return backend.ops.numpy.otto_cycle_efficiency(compression_ratio)
    compression_ratio = backend.ops.convert_to_tensor(compression_ratio)
    dtype = dtypes.promote_to_float_dtype(compression_ratio.dtype)
    compression_ratio = backend.ops.cast(compression_ratio, dtype)
    return backend.ops.numpy.subtract(1.0, backend.ops.numpy.power(compression_ratio, -0.4))''',
    ),
    dict(
        name='total_internal_reflection_angle', module='numpy', signature='n1, n2', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Critical angle (radians) for total internal reflection from a medium of index `n1` into one of index `n2`: `arcsin(n2 / n1)` when `n2 < n1`, else `pi / 2` (no total internal reflection).\n\nArguments:\n    n1: Refractive index of the incident medium.\n    n2: Refractive index of the second medium.\n\nReturns:\n    Output tensor.',
        ref='np.where(y < x, np.arcsin(np.where(y < x, y / x, 0.5)), np.pi / 2.0)',
        spec="- Dtype: `dtypes.result_type(n1, n2)` promoted to float; inputs broadcast.\n- Autodiff: arcsin'(1) is infinite at n1 == n2; double where (safe ratio 0.5) keeps gradients finite.",
        code='''def _total_internal_reflection_angle(n1, n2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "total_internal_reflection_angle"):
        return backend.ops.numpy.total_internal_reflection_angle(n1, n2)
    n1 = backend.ops.convert_to_tensor(n1)
    n2 = backend.ops.convert_to_tensor(n2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(n1.dtype, n2.dtype))
    n1 = backend.ops.cast(n1, dtype)
    n2 = backend.ops.cast(n2, dtype)
    guided = backend.ops.numpy.less(n2, n1)
    safe_ratio = backend.ops.numpy.where(guided, backend.ops.numpy.divide(n2, n1), backend.ops.numpy.full_like(backend.ops.numpy.add(n1, n2), 0.5))
    value = backend.ops.numpy.arcsin(safe_ratio)
    return backend.ops.numpy.where(guided, value, backend.ops.numpy.full_like(value, python_math.pi / 2.0))''',
    ),
    dict(
        name='fiber_numerical_aperture', module='numpy', signature='core_index, cladding_index', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Numerical aperture of a step-index optical fibre, `sqrt(n1**2 - n2**2)`, for core index `n1` and cladding index `n2`; `0` when `n2 >= n1` (no guidance).\n\nArguments:\n    core_index: Core refractive index `n1`.\n    cladding_index: Cladding refractive index `n2`.\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(np.maximum(np.square(x) - np.square(y), 0.0))',
        spec='- Dtype: `dtypes.result_type(core_index, cladding_index)` promoted to float; inputs broadcast.\n- Accuracy: `n1**2 - n2**2` as `(n1 - n2) * (n1 + n2)`.\n- Autodiff: double where so sqrt never sees 0 (infinite slope) or a negative value.',
        code='''def _fiber_numerical_aperture(core_index, cladding_index):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fiber_numerical_aperture"):
        return backend.ops.numpy.fiber_numerical_aperture(core_index, cladding_index)
    core_index = backend.ops.convert_to_tensor(core_index)
    cladding_index = backend.ops.convert_to_tensor(cladding_index)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(core_index.dtype, cladding_index.dtype))
    core_index = backend.ops.cast(core_index, dtype)
    cladding_index = backend.ops.cast(cladding_index, dtype)
    difference = backend.ops.numpy.multiply(backend.ops.numpy.subtract(core_index, cladding_index), backend.ops.numpy.add(core_index, cladding_index))
    guided = backend.ops.numpy.greater(difference, 0)
    safe_difference = backend.ops.numpy.where(guided, difference, backend.ops.numpy.ones_like(difference))
    value = backend.ops.numpy.sqrt(safe_difference)
    return backend.ops.numpy.where(guided, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='speed_of_sound_air', module='numpy', signature='air_temperature', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Speed of sound in dry air (m/s), `331.3 * sqrt(1 + T / 273.15)`, with air temperature `T` in C.\n\nArguments:\n    air_temperature: Air temperature (C).\n\nReturns:\n    Output tensor.',
        ref='331.3 * np.sqrt(1.0 + x / 273.15)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `air_temperature`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; above absolute zero the sqrt argument is positive.',
        code='''def _speed_of_sound_air(air_temperature):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "speed_of_sound_air"):
        return backend.ops.numpy.speed_of_sound_air(air_temperature)
    air_temperature = backend.ops.convert_to_tensor(air_temperature)
    dtype = dtypes.promote_to_float_dtype(air_temperature.dtype)
    air_temperature = backend.ops.cast(air_temperature, dtype)
    return backend.ops.numpy.multiply(331.3, backend.ops.numpy.sqrt(backend.ops.numpy.add(1.0, backend.ops.numpy.divide(air_temperature, 273.15))))''',
    ),
    dict(
        name='barometric_pressure', module='numpy', signature='altitude_km', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Air pressure (kPa) in the troposphere from the standard-atmosphere barometric formula `101.325 * (1 - L * h / T0)**5.25588`, with lapse rate `L = 6.5 K/km`, `T0 = 288.15 K` and altitude `h` in km.\n\nArguments:\n    altitude_km: Altitude above sea level (km, 0 to 11).\n\nReturns:\n    Output tensor.',
        ref='101.325 * np.power(1.0 - 6.5 * x / 288.15, 5.25588)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `altitude_km`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; the base stays positive within the troposphere.',
        code='''def _barometric_pressure(altitude_km):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "barometric_pressure"):
        return backend.ops.numpy.barometric_pressure(altitude_km)
    altitude_km = backend.ops.convert_to_tensor(altitude_km)
    dtype = dtypes.promote_to_float_dtype(altitude_km.dtype)
    altitude_km = backend.ops.cast(altitude_km, dtype)
    base = backend.ops.numpy.subtract(1.0, backend.ops.numpy.multiply(6.5 / 288.15, altitude_km))
    return backend.ops.numpy.multiply(101.325, backend.ops.numpy.power(base, 5.25588))''',
    ),
    dict(
        name='tetens_vapor_pressure', module='numpy', signature='air_temperature', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Saturation vapour pressure of water (kPa) over liquid from the Tetens equation, `0.61078 * exp(17.27 * T / (T + 237.3))`, with `T` in C (`T >= 0`).\n\nArguments:\n    air_temperature: Air temperature (C, >= 0).\n\nReturns:\n    Output tensor.',
        ref='0.61078 * np.exp(17.27 * x / (x + 237.3))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `air_temperature`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; the denominator is positive for T >= 0.',
        code='''def _tetens_vapor_pressure(air_temperature):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tetens_vapor_pressure"):
        return backend.ops.numpy.tetens_vapor_pressure(air_temperature)
    air_temperature = backend.ops.convert_to_tensor(air_temperature)
    dtype = dtypes.promote_to_float_dtype(air_temperature.dtype)
    air_temperature = backend.ops.cast(air_temperature, dtype)
    exponent = backend.ops.numpy.divide(backend.ops.numpy.multiply(17.27, air_temperature), backend.ops.numpy.add(air_temperature, 237.3))
    return backend.ops.numpy.multiply(0.61078, backend.ops.numpy.exp(exponent))''',
    ),
    dict(
        name='wind_chill_index', module='numpy', signature='air_temperature, wind_speed', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Wind chill index (C) from the North American formula `13.12 + 0.6215 * T - 11.37 * v**0.16 + 0.3965 * T * v**0.16`, with air temperature `T` in C and wind speed `v >= 0` in km/h.\n\nArguments:\n    air_temperature: Air temperature `T` (C).\n    wind_speed: Wind speed `v` at 10 m (km/h, >= 0).\n\nReturns:\n    Output tensor.',
        ref='13.12 + 0.6215 * x - 11.37 * np.power(y, 0.16) + 0.3965 * x * np.power(y, 0.16)',
        spec='- Dtype: `dtypes.result_type(air_temperature, wind_speed)` promoted to float; inputs broadcast.\n- Autodiff: d(v**0.16)/dv is infinite at v = 0; double where (safe v = 1) keeps gradients finite.',
        code='''def _wind_chill_index(air_temperature, wind_speed):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "wind_chill_index"):
        return backend.ops.numpy.wind_chill_index(air_temperature, wind_speed)
    air_temperature = backend.ops.convert_to_tensor(air_temperature)
    wind_speed = backend.ops.convert_to_tensor(wind_speed)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(air_temperature.dtype, wind_speed.dtype))
    air_temperature = backend.ops.cast(air_temperature, dtype)
    wind_speed = backend.ops.cast(wind_speed, dtype)
    positive = backend.ops.numpy.greater(wind_speed, 0)
    safe_v = backend.ops.numpy.where(positive, wind_speed, backend.ops.numpy.ones_like(wind_speed))
    v_pow = backend.ops.numpy.where(positive, backend.ops.numpy.power(safe_v, 0.16), backend.ops.numpy.zeros_like(wind_speed))
    base = backend.ops.numpy.add(13.12, backend.ops.numpy.multiply(0.6215, air_temperature))
    return backend.ops.numpy.add(base, backend.ops.numpy.multiply(v_pow, backend.ops.numpy.subtract(backend.ops.numpy.multiply(0.3965, air_temperature), 11.37)))''',
    ),
    dict(
        name='magnus_dew_point', module='numpy', signature='air_temperature, relative_humidity', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Dew point (C) from the Magnus formula (`b = 17.62`, `c = 243.12 C`): `c * g / (b - g)` with `g = ln(RH) + b * T / (c + T)`, air temperature `T` in C and relative humidity `RH` as a fraction in `[0, 1]`; the limit `-c` is returned at `RH == 0`.\n\nArguments:\n    air_temperature: Air temperature `T` (C).\n    relative_humidity: Relative humidity `RH` in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0, 243.12 * (np.log(np.where(y > 0, y, 1.0)) + 17.62 * x / (243.12 + x)) / (17.62 - np.log(np.where(y > 0, y, 1.0)) - 17.62 * x / (243.12 + x)), -243.12)',
        spec='- Dtype: `dtypes.result_type(air_temperature, relative_humidity)` promoted to float; inputs broadcast.\n- Autodiff: double where so log(0) never enters the graph; RH = 0 returns the limit -243.12.',
        code='''def _magnus_dew_point(air_temperature, relative_humidity):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "magnus_dew_point"):
        return backend.ops.numpy.magnus_dew_point(air_temperature, relative_humidity)
    air_temperature = backend.ops.convert_to_tensor(air_temperature)
    relative_humidity = backend.ops.convert_to_tensor(relative_humidity)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(air_temperature.dtype, relative_humidity.dtype))
    air_temperature = backend.ops.cast(air_temperature, dtype)
    relative_humidity = backend.ops.cast(relative_humidity, dtype)
    humid = backend.ops.numpy.greater(relative_humidity, 0)
    safe_rh = backend.ops.numpy.where(humid, relative_humidity, backend.ops.numpy.ones_like(relative_humidity))
    gamma = backend.ops.numpy.add(backend.ops.numpy.log(safe_rh), backend.ops.numpy.divide(backend.ops.numpy.multiply(17.62, air_temperature), backend.ops.numpy.add(air_temperature, 243.12)))
    value = backend.ops.numpy.divide(backend.ops.numpy.multiply(243.12, gamma), backend.ops.numpy.subtract(17.62, gamma))
    return backend.ops.numpy.where(humid, value, backend.ops.numpy.full_like(value, -243.12))''',
    ),
    dict(
        name='free_space_path_loss_db', module='numpy', signature='distance_km, frequency_ghz', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Free-space path loss (dB) `20 * log10(d) + 20 * log10(f) + 92.45` for distance `d` in km and frequency `f` in GHz; `-inf` when either is `0`.\n\nArguments:\n    distance_km: Link distance (km, >= 0).\n    frequency_ghz: Carrier frequency (GHz, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where((x > 0) & (y > 0), 20.0 * np.log10(np.where((x > 0) & (y > 0), x * y, 1.0)) + 92.45, -np.inf)',
        spec='- Dtype: `dtypes.result_type(distance_km, frequency_ghz)` promoted to float; inputs broadcast.\n- Autodiff: double where on both inputs so log10(0) never enters the graph; -inf limit has zero gradient.',
        code='''def _free_space_path_loss_db(distance_km, frequency_ghz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "free_space_path_loss_db"):
        return backend.ops.numpy.free_space_path_loss_db(distance_km, frequency_ghz)
    distance_km = backend.ops.convert_to_tensor(distance_km)
    frequency_ghz = backend.ops.convert_to_tensor(frequency_ghz)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(distance_km.dtype, frequency_ghz.dtype))
    distance_km = backend.ops.cast(distance_km, dtype)
    frequency_ghz = backend.ops.cast(frequency_ghz, dtype)
    valid = backend.ops.numpy.logical_and(backend.ops.numpy.greater(distance_km, 0), backend.ops.numpy.greater(frequency_ghz, 0))
    safe_d = backend.ops.numpy.where(valid, distance_km, backend.ops.numpy.ones_like(distance_km))
    safe_f = backend.ops.numpy.where(valid, frequency_ghz, backend.ops.numpy.ones_like(frequency_ghz))
    value = backend.ops.numpy.add(backend.ops.numpy.multiply(20.0, backend.ops.numpy.log10(backend.ops.numpy.multiply(safe_d, safe_f))), 92.45)
    return backend.ops.numpy.where(valid, value, backend.ops.numpy.full_like(value, -float("inf")))''',
    ),
    dict(
        name='black_scholes_call', module='numpy', signature='spot, strike', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Black-Scholes price of a European call with one year to expiry, continuously compounded risk-free rate `r = 0.03` and volatility `sigma = 0.25`: `S * N(d1) - K * exp(-r) * N(d2)` with `d1 = (ln(S / K) + r + sigma**2 / 2) / sigma` and `d2 = d1 - sigma`, where `N` is the standard normal CDF.\n\nArguments:\n    spot: Spot price `S` (> 0).\n    strike: Strike price `K` (> 0).\n\nReturns:\n    Output tensor.',
        ref='x * sp.special.ndtr((np.log(x / y) + 0.06125) / 0.25) - y * np.exp(-0.03) * sp.special.ndtr((np.log(x / y) + 0.06125) / 0.25 - 0.25)',
        spec='- Dtype: `dtypes.result_type(spot, strike)` promoted to float; inputs broadcast.\n- `r + sigma**2 / 2 = 0.06125`; normal CDF as `0.5 * (1 + erf(z / sqrt(2)))` via backend.ops.math.erf.',
        code='''def _black_scholes_call(spot, strike):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "black_scholes_call"):
        return backend.ops.numpy.black_scholes_call(spot, strike)
    spot = backend.ops.convert_to_tensor(spot)
    strike = backend.ops.convert_to_tensor(strike)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(spot.dtype, strike.dtype))
    spot = backend.ops.cast(spot, dtype)
    strike = backend.ops.cast(strike, dtype)
    d1 = backend.ops.numpy.divide(backend.ops.numpy.add(backend.ops.numpy.log(backend.ops.numpy.divide(spot, strike)), 0.06125), 0.25)
    d2 = backend.ops.numpy.subtract(d1, 0.25)
    inv_sqrt2 = 1.0 / python_math.sqrt(2.0)
    cdf1 = backend.ops.numpy.multiply(0.5, backend.ops.numpy.add(1.0, backend.ops.math.erf(backend.ops.numpy.multiply(d1, inv_sqrt2))))
    cdf2 = backend.ops.numpy.multiply(0.5, backend.ops.numpy.add(1.0, backend.ops.math.erf(backend.ops.numpy.multiply(d2, inv_sqrt2))))
    return backend.ops.numpy.subtract(backend.ops.numpy.multiply(spot, cdf1), backend.ops.numpy.multiply(backend.ops.numpy.multiply(strike, python_math.exp(-0.03)), cdf2))''',
    ),
    dict(
        name='continuous_discount_factor', module='numpy', signature='rate, years', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Continuously compounded discount factor `exp(-r * t)` for annual rate `r` and horizon `t` in years.\n\nArguments:\n    rate: Continuously compounded annual rate `r`.\n    years: Horizon `t` (years).\n\nReturns:\n    Output tensor.',
        ref='np.exp(-x * y)',
        spec='- Dtype: `dtypes.result_type(rate, years)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _continuous_discount_factor(rate, years):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "continuous_discount_factor"):
        return backend.ops.numpy.continuous_discount_factor(rate, years)
    rate = backend.ops.convert_to_tensor(rate)
    years = backend.ops.convert_to_tensor(years)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(rate.dtype, years.dtype))
    rate = backend.ops.cast(rate, dtype)
    years = backend.ops.cast(years, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.multiply(rate, years)))''',
    ),
    dict(
        name='monthly_compound_growth', module='numpy', signature='years', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Growth factor of a deposit compounded monthly at a 5% nominal annual rate after `years` years: `(1 + 0.05 / 12)**(12 * years)`.\n\nArguments:\n    years: Time in years.\n\nReturns:\n    Output tensor.',
        ref='np.power(1.0 + 0.05 / 12.0, 12.0 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `years`: ints -> floatx, float16/bfloat16/float64 kept.\n- `exp(12 * t * log1p(0.05 / 12))` with the log folded into a Python constant.',
        code='''def _monthly_compound_growth(years):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "monthly_compound_growth"):
        return backend.ops.numpy.monthly_compound_growth(years)
    years = backend.ops.convert_to_tensor(years)
    dtype = dtypes.promote_to_float_dtype(years.dtype)
    years = backend.ops.cast(years, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(years, 12.0 * python_math.log1p(0.05 / 12.0)))''',
    ),
    dict(
        name='annuity_present_value_factor', module='numpy', signature='rate, periods', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Present value of an ordinary annuity paying 1 per period, `(1 - (1 + r)**(-n)) / r`, for per-period rate `r >= 0` and `n` periods; the limit `n` is returned at `rate == 0`.\n\nArguments:\n    rate: Per-period interest rate `r` (>= 0).\n    periods: Number of periods `n` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='(lambda r, n: np.where(r == 0, n, -np.expm1(-n * np.log1p(np.where(r == 0, 1.0, r))) / np.where(r == 0, 1.0, r)))(x.astype(np.float64), y.astype(np.float64))',
        spec='- Dtype: `dtypes.result_type(rate, periods)` promoted to float; inputs broadcast.\n- Accuracy: `1 - (1 + r)**-n` as `-expm1(-n * log1p(r))`.\n- Autodiff: double where on r == 0 (safe rate 1) so 0/0 never enters the graph; the limit is n.',
        code='''def _annuity_present_value_factor(rate, periods):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "annuity_present_value_factor"):
        return backend.ops.numpy.annuity_present_value_factor(rate, periods)
    rate = backend.ops.convert_to_tensor(rate)
    periods = backend.ops.convert_to_tensor(periods)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(rate.dtype, periods.dtype))
    rate = backend.ops.cast(rate, dtype)
    periods = backend.ops.cast(periods, dtype)
    is_zero = backend.ops.numpy.equal(rate, 0)
    safe_rate = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(rate), rate)
    discounted = backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(backend.ops.numpy.multiply(periods, backend.ops.numpy.log1p(safe_rate)))))
    value = backend.ops.numpy.divide(discounted, safe_rate)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.add(periods, backend.ops.numpy.zeros_like(value)), value)''',
    ),
    dict(
        name='effective_annual_rate_monthly', module='numpy', signature='nominal_rate', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Effective annual rate of a nominal annual rate compounded monthly: `(1 + r / 12)**12 - 1` (`r >= 0`).\n\nArguments:\n    nominal_rate: Nominal annual rate `r` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.expm1(12.0 * np.log1p(x.astype(np.float64) / 12.0))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `nominal_rate`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: `expm1(12 * log1p(r / 12))` avoids cancellation for small rates.',
        code='''def _effective_annual_rate_monthly(nominal_rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "effective_annual_rate_monthly"):
        return backend.ops.numpy.effective_annual_rate_monthly(nominal_rate)
    nominal_rate = backend.ops.convert_to_tensor(nominal_rate)
    dtype = dtypes.promote_to_float_dtype(nominal_rate.dtype)
    nominal_rate = backend.ops.cast(nominal_rate, dtype)
    return backend.ops.numpy.expm1(backend.ops.numpy.multiply(12.0, backend.ops.numpy.log1p(backend.ops.numpy.divide(nominal_rate, 12.0))))''',
    ),
    dict(
        name='net_present_value', module='numpy', signature='cashflows, axis=-1', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Net present value of end-of-period cash flows along `axis` at a 5% discount rate per period: `sum(c_t / 1.05**t)` for `t = 1..n`.\n\nArguments:\n    cashflows: Cash flows, one per period along `axis`.\n    axis: Period axis (default: last).\n\nReturns:\n    Output tensor.',
        ref='np.sum(x / 1.05 ** np.arange(1, x.shape[-1] + 1), axis=-1)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `cashflows`: ints -> floatx, float16/bfloat16/float64 kept.\n- Shapes: discount factors from arange over `backend.ops.shape(x)[axis]`, reshaped to broadcast along `axis`.\n- `1.05**-t` as `exp(-t * ln(1.05))`.',
        code='''def _net_present_value(cashflows, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "net_present_value"):
        return backend.ops.numpy.net_present_value(cashflows, axis=axis)
    cashflows = backend.ops.convert_to_tensor(cashflows)
    dtype = dtypes.promote_to_float_dtype(cashflows.dtype)
    cashflows = backend.ops.cast(cashflows, dtype)
    ndim = len(cashflows.shape)
    axis = canonicalize_axis(axis, ndim)
    n = backend.ops.shape(cashflows)[axis]
    periods = backend.ops.numpy.arange(1, n + 1, dtype=dtype)
    discount = backend.ops.numpy.exp(backend.ops.numpy.multiply(periods, -python_math.log(1.05)))
    discount = backend.ops.numpy.reshape(discount, [-1] + [1] * (ndim - axis - 1))
    return backend.ops.numpy.sum(backend.ops.numpy.multiply(cashflows, discount), axis=axis)''',
    ),
    dict(
        name='macaulay_duration', module='numpy', signature='cashflows, axis=-1', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Macaulay duration (in periods) of non-negative end-of-period cash flows along `axis` at a 5% yield per period: `sum(t * PV_t) / sum(PV_t)` with `PV_t = c_t / 1.05**t`, `t = 1..n`. Slices with no cash flow give `0`.\n\nArguments:\n    cashflows: Non-negative cash flows along `axis`.\n    axis: Period axis (default: last).\n\nReturns:\n    Output tensor.',
        ref='(lambda pv, t: np.where(np.sum(pv, -1) == 0, 0.0, np.sum(t * pv, -1) / np.where(np.sum(pv, -1) == 0, 1.0, np.sum(pv, -1))))(x / 1.05 ** np.arange(1, x.shape[-1] + 1), np.arange(1, x.shape[-1] + 1))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `cashflows`: ints -> floatx, float16/bfloat16/float64 kept.\n- Shapes: period index from arange, reshaped to broadcast along `axis`.\n- Autodiff: double where on a zero total present value (safe total 1).',
        code='''def _macaulay_duration(cashflows, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "macaulay_duration"):
        return backend.ops.numpy.macaulay_duration(cashflows, axis=axis)
    cashflows = backend.ops.convert_to_tensor(cashflows)
    dtype = dtypes.promote_to_float_dtype(cashflows.dtype)
    cashflows = backend.ops.cast(cashflows, dtype)
    ndim = len(cashflows.shape)
    axis = canonicalize_axis(axis, ndim)
    n = backend.ops.shape(cashflows)[axis]
    periods = backend.ops.numpy.arange(1, n + 1, dtype=dtype)
    periods = backend.ops.numpy.reshape(periods, [-1] + [1] * (ndim - axis - 1))
    present = backend.ops.numpy.multiply(cashflows, backend.ops.numpy.exp(backend.ops.numpy.multiply(periods, -python_math.log(1.05))))
    total = backend.ops.numpy.sum(present, axis=axis)
    weighted = backend.ops.numpy.sum(backend.ops.numpy.multiply(periods, present), axis=axis)
    is_zero = backend.ops.numpy.equal(total, 0)
    safe_total = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(total), total)
    value = backend.ops.numpy.divide(weighted, safe_total)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='sortino_ratio', module='numpy', signature='returns, axis=-1', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Sortino ratio along `axis` with a zero target return: `mean(r) / sqrt(mean(min(r, 0)**2))`; `0` where the downside deviation is `0`.\n\nArguments:\n    returns: Periodic returns along `axis`.\n    axis: Time axis (default: last).\n\nReturns:\n    Output tensor.',
        ref='(lambda m, d: np.where(d == 0, 0.0, m / np.sqrt(np.where(d == 0, 1.0, d))))(np.mean(x, -1), np.mean(np.square(np.minimum(x, 0.0)), -1))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `returns`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where on zero downside variance so sqrt(0) and the division never enter the graph.',
        code='''def _sortino_ratio(returns, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sortino_ratio"):
        return backend.ops.numpy.sortino_ratio(returns, axis=axis)
    returns = backend.ops.convert_to_tensor(returns)
    dtype = dtypes.promote_to_float_dtype(returns.dtype)
    returns = backend.ops.cast(returns, dtype)
    mean_return = backend.ops.numpy.mean(returns, axis=axis)
    downside = backend.ops.numpy.mean(backend.ops.numpy.square(backend.ops.numpy.minimum(returns, 0.0)), axis=axis)
    is_zero = backend.ops.numpy.equal(downside, 0)
    safe_downside = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(downside), downside)
    value = backend.ops.numpy.divide(mean_return, backend.ops.numpy.sqrt(safe_downside))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='cagr_five_years', module='numpy', signature='start_value, end_value', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Compound annual growth rate over five years: `(end / start)**(1 / 5) - 1`.\n\nArguments:\n    start_value: Value at the start (> 0).\n    end_value: Value after five years (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.power(y / x, 0.2) - 1.0',
        spec='- Dtype: `dtypes.result_type(start_value, end_value)` promoted to float; inputs broadcast.\n- Accuracy: `expm1(log(ratio) / 5)` avoids cancellation near zero growth.',
        code='''def _cagr_five_years(start_value, end_value):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cagr_five_years"):
        return backend.ops.numpy.cagr_five_years(start_value, end_value)
    start_value = backend.ops.convert_to_tensor(start_value)
    end_value = backend.ops.convert_to_tensor(end_value)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(start_value.dtype, end_value.dtype))
    start_value = backend.ops.cast(start_value, dtype)
    end_value = backend.ops.cast(end_value, dtype)
    return backend.ops.numpy.expm1(backend.ops.numpy.multiply(0.2, backend.ops.numpy.log(backend.ops.numpy.divide(end_value, start_value))))''',
    ),
    dict(
        name='fisher_real_rate', module='numpy', signature='nominal_rate, inflation_rate', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Real interest rate from the exact Fisher relation `(1 + i) / (1 + pi) - 1 = (i - pi) / (1 + pi)`.\n\nArguments:\n    nominal_rate: Nominal rate `i`.\n    inflation_rate: Inflation rate `pi` (> -1).\n\nReturns:\n    Output tensor.',
        ref='(x - y) / (1.0 + y)',
        spec='- Dtype: `dtypes.result_type(nominal_rate, inflation_rate)` promoted to float; inputs broadcast.\n- Accuracy: `(i - pi) / (1 + pi)` avoids cancellation of `(1 + i) / (1 + pi) - 1`.',
        code='''def _fisher_real_rate(nominal_rate, inflation_rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fisher_real_rate"):
        return backend.ops.numpy.fisher_real_rate(nominal_rate, inflation_rate)
    nominal_rate = backend.ops.convert_to_tensor(nominal_rate)
    inflation_rate = backend.ops.convert_to_tensor(inflation_rate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(nominal_rate.dtype, inflation_rate.dtype))
    nominal_rate = backend.ops.cast(nominal_rate, dtype)
    inflation_rate = backend.ops.cast(inflation_rate, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.subtract(nominal_rate, inflation_rate), backend.ops.numpy.add(1.0, inflation_rate))''',
    ),
    dict(
        name='arrhenius_rate_ratio', module='numpy', signature='temperature_ratio', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Arrhenius rate constant relative to a reference temperature, `k(T) / k(T_ref) = exp(-Ea / R * (1 / T - 1 / T_ref))`, for a reaction with `Ea / (R * T_ref) = 8` and `temperature_ratio = T / T_ref >= 0`; the limit `0` is returned at `T == 0`.\n\nArguments:\n    temperature_ratio: Absolute temperature over the reference temperature (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0, np.exp(-8.0 * (1.0 / np.where(x > 0, x, 1.0) - 1.0)), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `temperature_ratio`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where (safe T = 1) so 1/0 never enters the graph; exact 0 at T == 0.',
        code='''def _arrhenius_rate_ratio(temperature_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "arrhenius_rate_ratio"):
        return backend.ops.numpy.arrhenius_rate_ratio(temperature_ratio)
    temperature_ratio = backend.ops.convert_to_tensor(temperature_ratio)
    dtype = dtypes.promote_to_float_dtype(temperature_ratio.dtype)
    temperature_ratio = backend.ops.cast(temperature_ratio, dtype)
    positive = backend.ops.numpy.greater(temperature_ratio, 0)
    safe_t = backend.ops.numpy.where(positive, temperature_ratio, backend.ops.numpy.ones_like(temperature_ratio))
    value = backend.ops.numpy.exp(backend.ops.numpy.multiply(-8.0, backend.ops.numpy.subtract(backend.ops.numpy.divide(1.0, safe_t), 1.0)))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='michaelis_menten_rate', module='numpy', signature='substrate, km, vmax=1.0', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Michaelis-Menten reaction rate `vmax * S / (Km + S)` for non-negative substrate concentration `S` and Michaelis constant `Km`; `0` where `S + Km == 0`.\n\nArguments:\n    substrate: Substrate concentration `S` (>= 0).\n    km: Michaelis constant `Km` (>= 0).\n    vmax: Maximum rate (Python float, default 1.0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x + y == 0, 0.0, x / np.where(x + y == 0, 1.0, x + y))',
        spec='- Dtype: `dtypes.result_type(substrate, km)` promoted to float; inputs broadcast.\n- Autodiff: double where on `S + Km == 0` (safe denominator 1) so 0/0 never enters the graph.',
        code='''def _michaelis_menten_rate(substrate, km, vmax=1.0):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "michaelis_menten_rate"):
        return backend.ops.numpy.michaelis_menten_rate(substrate, km, vmax=vmax)
    substrate = backend.ops.convert_to_tensor(substrate)
    km = backend.ops.convert_to_tensor(km)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(substrate.dtype, km.dtype))
    substrate = backend.ops.cast(substrate, dtype)
    km = backend.ops.cast(km, dtype)
    denom = backend.ops.numpy.add(km, substrate)
    is_zero = backend.ops.numpy.equal(denom, 0)
    safe_denom = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(denom), denom)
    value = backend.ops.numpy.divide(backend.ops.numpy.multiply(vmax, substrate), safe_denom)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='hill_occupancy', module='numpy', signature='ligand, kd', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Fractional receptor occupancy from the Hill equation with Hill coefficient 2.5: `L**2.5 / (Kd**2.5 + L**2.5)` for non-negative ligand concentration `L` and dissociation constant `Kd`; `0` where both are `0`.\n\nArguments:\n    ligand: Ligand concentration `L` (>= 0).\n    kd: Dissociation constant `Kd` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x**2.5 + y**2.5 == 0, 0.0, x**2.5 / np.where(x**2.5 + y**2.5 == 0, 1.0, x**2.5 + y**2.5))',
        spec='- Dtype: `dtypes.result_type(ligand, kd)` promoted to float; inputs broadcast.\n- Autodiff: double where on a zero denominator; d(x**2.5)/dx = 0 at x = 0, so the powers are safe.',
        code='''def _hill_occupancy(ligand, kd):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hill_occupancy"):
        return backend.ops.numpy.hill_occupancy(ligand, kd)
    ligand = backend.ops.convert_to_tensor(ligand)
    kd = backend.ops.convert_to_tensor(kd)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(ligand.dtype, kd.dtype))
    ligand = backend.ops.cast(ligand, dtype)
    kd = backend.ops.cast(kd, dtype)
    ligand_n = backend.ops.numpy.power(ligand, 2.5)
    kd_n = backend.ops.numpy.power(kd, 2.5)
    denom = backend.ops.numpy.add(ligand_n, kd_n)
    is_zero = backend.ops.numpy.equal(denom, 0)
    safe_denom = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(denom), denom)
    value = backend.ops.numpy.divide(ligand_n, safe_denom)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='henderson_hasselbalch_ph', module='numpy', signature='acid_concentration, base_concentration', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Buffer pH from the Henderson-Hasselbalch equation for acetic acid (`pKa = 4.76`): `pKa + log10([A-] / [HA])`.\n\nArguments:\n    acid_concentration: Weak-acid concentration `[HA]` (> 0).\n    base_concentration: Conjugate-base concentration `[A-]` (> 0).\n\nReturns:\n    Output tensor.',
        ref='4.76 + np.log10(y / x)',
        spec='- Dtype: `dtypes.result_type(acid_concentration, base_concentration)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _henderson_hasselbalch_ph(acid_concentration, base_concentration):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "henderson_hasselbalch_ph"):
        return backend.ops.numpy.henderson_hasselbalch_ph(acid_concentration, base_concentration)
    acid_concentration = backend.ops.convert_to_tensor(acid_concentration)
    base_concentration = backend.ops.convert_to_tensor(base_concentration)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(acid_concentration.dtype, base_concentration.dtype))
    acid_concentration = backend.ops.cast(acid_concentration, dtype)
    base_concentration = backend.ops.cast(base_concentration, dtype)
    return backend.ops.numpy.add(4.76, backend.ops.numpy.log10(backend.ops.numpy.divide(base_concentration, acid_concentration)))''',
    ),
    dict(
        name='weak_acid_ph', module='numpy', signature='concentration', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='pH of a weak monoprotic acid solution (acetic acid, `Ka = 1.8e-5`) of formal `concentration` (mol/L), from the exact quadratic `[H+] = (-Ka + sqrt(Ka**2 + 4 * Ka * c)) / 2`, ignoring water autoionization.\n\nArguments:\n    concentration: Formal acid concentration `c` (mol/L, > 0).\n\nReturns:\n    Output tensor.',
        ref='-np.log10(2.0 * 1.8e-5 * x.astype(np.float64) / (1.8e-5 + np.sqrt(1.8e-5**2 + 4.0 * 1.8e-5 * x.astype(np.float64))))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `concentration`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: rationalized root `2 * Ka * c / (Ka + sqrt(Ka**2 + 4 Ka c))` avoids cancellation.',
        code='''def _weak_acid_ph(concentration):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "weak_acid_ph"):
        return backend.ops.numpy.weak_acid_ph(concentration)
    concentration = backend.ops.convert_to_tensor(concentration)
    dtype = dtypes.promote_to_float_dtype(concentration.dtype)
    concentration = backend.ops.cast(concentration, dtype)
    root = backend.ops.numpy.sqrt(backend.ops.numpy.add(1.8e-5 * 1.8e-5, backend.ops.numpy.multiply(4.0 * 1.8e-5, concentration)))
    hydronium = backend.ops.numpy.divide(backend.ops.numpy.multiply(2.0 * 1.8e-5, concentration), backend.ops.numpy.add(root, 1.8e-5))
    return backend.ops.numpy.negative(backend.ops.numpy.log10(hydronium))''',
    ),
    dict(
        name='nernst_potential_mv', module='numpy', signature='outside_concentration, inside_concentration', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Nernst equilibrium potential (mV) of a monovalent cation at 37 C: `1000 * R * T / F * ln(c_out / c_in)` with `R = 8.314462618`, `T = 310.15 K` and `F = 96485.33212`.\n\nArguments:\n    outside_concentration: Extracellular concentration (> 0).\n    inside_concentration: Intracellular concentration (> 0).\n\nReturns:\n    Output tensor.',
        ref='1000.0 * 8.314462618 * 310.15 / 96485.33212 * np.log(x / y)',
        spec='- Dtype: `dtypes.result_type(outside_concentration, inside_concentration)` promoted to float; inputs broadcast.\n- `1000 * R * T / F = 26.726659112967557 mV`; elementwise with broadcasting.',
        code='''def _nernst_potential_mv(outside_concentration, inside_concentration):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "nernst_potential_mv"):
        return backend.ops.numpy.nernst_potential_mv(outside_concentration, inside_concentration)
    outside_concentration = backend.ops.convert_to_tensor(outside_concentration)
    inside_concentration = backend.ops.convert_to_tensor(inside_concentration)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(outside_concentration.dtype, inside_concentration.dtype))
    outside_concentration = backend.ops.cast(outside_concentration, dtype)
    inside_concentration = backend.ops.cast(inside_concentration, dtype)
    return backend.ops.numpy.multiply(26.726659112967557, backend.ops.numpy.log(backend.ops.numpy.divide(outside_concentration, inside_concentration)))''',
    ),
    dict(
        name='beer_lambert_transmittance', module='numpy', signature='concentration, path_length', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Fraction of light transmitted through a sample by the Beer-Lambert law, `10**(-epsilon * c * l)`, for molar absorptivity `epsilon = 0.8 L / (mol cm)`, concentration in mol/L and path length in cm.\n\nArguments:\n    concentration: Concentration `c` (mol/L, >= 0).\n    path_length: Path length `l` (cm, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.power(10.0, -0.8 * x * y)',
        spec='- Dtype: `dtypes.result_type(concentration, path_length)` promoted to float; inputs broadcast.\n- `10**(-A)` as `exp(-A * ln(10))`; elementwise with broadcasting.',
        code='''def _beer_lambert_transmittance(concentration, path_length):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "beer_lambert_transmittance"):
        return backend.ops.numpy.beer_lambert_transmittance(concentration, path_length)
    concentration = backend.ops.convert_to_tensor(concentration)
    path_length = backend.ops.convert_to_tensor(path_length)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(concentration.dtype, path_length.dtype))
    concentration = backend.ops.cast(concentration, dtype)
    path_length = backend.ops.cast(path_length, dtype)
    absorbance = backend.ops.numpy.multiply(0.8, backend.ops.numpy.multiply(concentration, path_length))
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(absorbance, -python_math.log(10.0)))''',
    ),
    dict(
        name='antoine_water_vapor_pressure', module='numpy', signature='temperature_c', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Vapour pressure of water (mmHg) from the Antoine equation with the 1-100 C constants: `10**(8.07131 - 1730.63 / (233.426 + T))`, `T` in C.\n\nArguments:\n    temperature_c: Water temperature (C).\n\nReturns:\n    Output tensor.',
        ref='np.power(10.0, 8.07131 - 1730.63 / (233.426 + x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `temperature_c`: ints -> floatx, float16/bfloat16/float64 kept.\n- `10**e` as `exp(e * ln(10))`; elementwise.',
        code='''def _antoine_water_vapor_pressure(temperature_c):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "antoine_water_vapor_pressure"):
        return backend.ops.numpy.antoine_water_vapor_pressure(temperature_c)
    temperature_c = backend.ops.convert_to_tensor(temperature_c)
    dtype = dtypes.promote_to_float_dtype(temperature_c.dtype)
    temperature_c = backend.ops.cast(temperature_c, dtype)
    exponent = backend.ops.numpy.subtract(8.07131, backend.ops.numpy.divide(1730.63, backend.ops.numpy.add(temperature_c, 233.426)))
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(exponent, python_math.log(10.0)))''',
    ),
    dict(
        name='second_order_concentration', module='numpy', signature='initial_concentration, rate_time', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Reactant concentration under second-order kinetics, `[A] = [A]0 / (1 + [A]0 * k * t)`, where `rate_time = k * t >= 0`.\n\nArguments:\n    initial_concentration: Initial concentration `[A]0` (>= 0).\n    rate_time: Product `k * t` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='x / (1.0 + x * y)',
        spec='- Dtype: `dtypes.result_type(initial_concentration, rate_time)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; the denominator is >= 1.',
        code='''def _second_order_concentration(initial_concentration, rate_time):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "second_order_concentration"):
        return backend.ops.numpy.second_order_concentration(initial_concentration, rate_time)
    initial_concentration = backend.ops.convert_to_tensor(initial_concentration)
    rate_time = backend.ops.convert_to_tensor(rate_time)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(initial_concentration.dtype, rate_time.dtype))
    initial_concentration = backend.ops.cast(initial_concentration, dtype)
    rate_time = backend.ops.cast(rate_time, dtype)
    return backend.ops.numpy.divide(initial_concentration, backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(initial_concentration, rate_time)))''',
    ),
    dict(
        name='debye_huckel_activity_coeff', module='numpy', signature='ionic_strength', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Activity coefficient of a monovalent ion in water at 25 C from the extended Debye-Hueckel law, `10**(-0.509 * sqrt(I) / (1 + sqrt(I)))`, for ionic strength `I >= 0` (mol/L).\n\nArguments:\n    ionic_strength: Ionic strength `I` (mol/L, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.power(10.0, -0.509 * np.sqrt(x) / (1.0 + np.sqrt(x)))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `ionic_strength`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: sqrt has infinite slope at I = 0; double where (safe I = 1) keeps gradients finite.',
        code='''def _debye_huckel_activity_coeff(ionic_strength):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "debye_huckel_activity_coeff"):
        return backend.ops.numpy.debye_huckel_activity_coeff(ionic_strength)
    ionic_strength = backend.ops.convert_to_tensor(ionic_strength)
    dtype = dtypes.promote_to_float_dtype(ionic_strength.dtype)
    ionic_strength = backend.ops.cast(ionic_strength, dtype)
    positive = backend.ops.numpy.greater(ionic_strength, 0)
    safe_i = backend.ops.numpy.where(positive, ionic_strength, backend.ops.numpy.ones_like(ionic_strength))
    root = backend.ops.numpy.where(positive, backend.ops.numpy.sqrt(safe_i), backend.ops.numpy.zeros_like(ionic_strength))
    log10_gamma = backend.ops.numpy.divide(backend.ops.numpy.multiply(-0.509, root), backend.ops.numpy.add(1.0, root))
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(log10_gamma, python_math.log(10.0)))''',
    ),
    dict(
        name='einstein_heat_capacity_ratio', module='numpy', signature='theta_ratio', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Einstein-solid heat capacity relative to the Dulong-Petit value `3Nk`: `x**2 * exp(x) / (exp(x) - 1)**2` with `theta_ratio = x = theta_E / T >= 0`; the limit `1` is returned at `x == 0`.\n\nArguments:\n    theta_ratio: Einstein temperature over temperature (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x == 0, 1.0, np.square(0.5 * x / np.sinh(0.5 * np.where(x == 0, 1.0, x))))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `theta_ratio`: ints -> floatx, float16/bfloat16/float64 kept.\n- Identity: `x**2 e**x / (e**x - 1)**2 = ((x / 2) / sinh(x / 2))**2` (no overflow of exp(x)**2).\n- Autodiff: double where (safe x = 1) so 0/0 never enters the graph; the limit is 1.',
        code='''def _einstein_heat_capacity_ratio(theta_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "einstein_heat_capacity_ratio"):
        return backend.ops.numpy.einstein_heat_capacity_ratio(theta_ratio)
    theta_ratio = backend.ops.convert_to_tensor(theta_ratio)
    dtype = dtypes.promote_to_float_dtype(theta_ratio.dtype)
    theta_ratio = backend.ops.cast(theta_ratio, dtype)
    is_zero = backend.ops.numpy.equal(theta_ratio, 0)
    safe_x = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(theta_ratio), theta_ratio)
    half = backend.ops.numpy.multiply(0.5, safe_x)
    value = backend.ops.numpy.square(backend.ops.numpy.divide(half, backend.ops.numpy.sinh(half)))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(value), value)''',
    ),
    dict(
        name='langevin_function', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Langevin function `L(x) = coth(x) - 1 / x` (mean dipole alignment in a field), with `L(0) = 0` and `L(+-inf) = +-1`. It must stay accurate for small `|x|`, where both terms nearly cancel.\n\nArguments:\n    x: Reduced field `mu * B / (k * T)`.\n\nReturns:\n    Output tensor.',
        ref='(lambda v: np.where(v == 0, 0.0, 1.0 / np.tanh(np.where(v == 0, 1.0, v)) - 1.0 / np.where(v == 0, 1.0, v)))(x.astype(np.float64))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: series `x/3 - x**3/45 + 2 x**5/945` for |x| < 0.3 avoids cancellation of coth(x) - 1/x.\n- Autodiff: double where (safe x = 1 in the exact branch) so 1/0 never enters the graph.\n- Edges: +-inf give +-1 and NaN propagates through the exact branch.',
        code='''def _langevin_function(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "langevin_function"):
        return backend.ops.numpy.langevin_function(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    small = backend.ops.numpy.less(backend.ops.numpy.abs(x), 0.3)
    safe_x = backend.ops.numpy.where(small, backend.ops.numpy.ones_like(x), x)
    exact = backend.ops.numpy.subtract(backend.ops.numpy.divide(1.0, backend.ops.numpy.tanh(safe_x)), backend.ops.numpy.divide(1.0, safe_x))
    x2 = backend.ops.numpy.square(x)
    series = backend.ops.numpy.multiply(x, backend.ops.numpy.subtract(1.0 / 3.0, backend.ops.numpy.multiply(x2, backend.ops.numpy.subtract(1.0 / 45.0, backend.ops.numpy.multiply(x2, 2.0 / 945.0)))))
    return backend.ops.numpy.where(small, series, exact)''',
    ),
    dict(
        name='henyey_greenstein_phase', module='numpy', signature='cos_angle', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Henyey-Greenstein scattering phase function with asymmetry parameter `g = 0.7`: `(1 - g**2) / (4 * pi * (1 + g**2 - 2 * g * mu)**1.5)`, where `mu` is the cosine of the scattering angle.\n\nArguments:\n    cos_angle: Cosine of the scattering angle `mu` in [-1, 1].\n\nReturns:\n    Output tensor.',
        ref='(1.0 - 0.49) / (4.0 * np.pi * (1.49 - 1.4 * x) ** 1.5)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `cos_angle`: ints -> floatx, float16/bfloat16/float64 kept.\n- `base**1.5 = base * sqrt(base)`; the base is >= 0.09 on [-1, 1].',
        code='''def _henyey_greenstein_phase(cos_angle):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "henyey_greenstein_phase"):
        return backend.ops.numpy.henyey_greenstein_phase(cos_angle)
    cos_angle = backend.ops.convert_to_tensor(cos_angle)
    dtype = dtypes.promote_to_float_dtype(cos_angle.dtype)
    cos_angle = backend.ops.cast(cos_angle, dtype)
    base = backend.ops.numpy.subtract(1.49, backend.ops.numpy.multiply(1.4, cos_angle))
    return backend.ops.numpy.divide(0.51 / (4.0 * python_math.pi), backend.ops.numpy.multiply(base, backend.ops.numpy.sqrt(base)))''',
    ),
    dict(
        name='competitive_inhibition_rate', module='numpy', signature='substrate, inhibitor', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Enzyme rate (in units of `vmax`) under competitive inhibition: `S / (Km * (1 + I / Ki) + S)` with `Km = 0.5` and `Ki = 0.2`.\n\nArguments:\n    substrate: Substrate concentration `S` (>= 0).\n    inhibitor: Inhibitor concentration `I` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='x / (0.5 * (1.0 + y / 0.2) + x)',
        spec='- Dtype: `dtypes.result_type(substrate, inhibitor)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; the denominator is >= 0.5.',
        code='''def _competitive_inhibition_rate(substrate, inhibitor):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "competitive_inhibition_rate"):
        return backend.ops.numpy.competitive_inhibition_rate(substrate, inhibitor)
    substrate = backend.ops.convert_to_tensor(substrate)
    inhibitor = backend.ops.convert_to_tensor(inhibitor)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(substrate.dtype, inhibitor.dtype))
    substrate = backend.ops.cast(substrate, dtype)
    inhibitor = backend.ops.cast(inhibitor, dtype)
    apparent_km = backend.ops.numpy.multiply(0.5, backend.ops.numpy.add(1.0, backend.ops.numpy.divide(inhibitor, 0.2)))
    return backend.ops.numpy.divide(substrate, backend.ops.numpy.add(apparent_km, substrate))''',
    ),
    dict(
        name='lognormal_mean', module='numpy', signature='mu, sigma', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Mean of a log-normal distribution with log-scale mean `mu` and log-scale standard deviation `sigma`: `exp(mu + sigma**2 / 2)`.\n\nArguments:\n    mu: Mean of the underlying normal.\n    sigma: Standard deviation of the underlying normal.\n\nReturns:\n    Output tensor.',
        ref='np.exp(x + 0.5 * np.square(y))',
        spec='- Dtype: `dtypes.result_type(mu, sigma)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _lognormal_mean(mu, sigma):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lognormal_mean"):
        return backend.ops.numpy.lognormal_mean(mu, sigma)
    mu = backend.ops.convert_to_tensor(mu)
    sigma = backend.ops.convert_to_tensor(sigma)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mu.dtype, sigma.dtype))
    mu = backend.ops.cast(mu, dtype)
    sigma = backend.ops.cast(sigma, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.add(mu, backend.ops.numpy.multiply(0.5, backend.ops.numpy.square(sigma))))''',
    ),
    dict(
        name='lognormal_variance', module='numpy', signature='mu, sigma', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Variance of a log-normal distribution: `(exp(sigma**2) - 1) * exp(2 * mu + sigma**2)`.\n\nArguments:\n    mu: Mean of the underlying normal.\n    sigma: Standard deviation of the underlying normal.\n\nReturns:\n    Output tensor.',
        ref='np.expm1(np.square(y)) * np.exp(2.0 * x + np.square(y))',
        spec='- Dtype: `dtypes.result_type(mu, sigma)` promoted to float; inputs broadcast.\n- Accuracy: expm1(sigma**2) for small sigma; elementwise with broadcasting.',
        code='''def _lognormal_variance(mu, sigma):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lognormal_variance"):
        return backend.ops.numpy.lognormal_variance(mu, sigma)
    mu = backend.ops.convert_to_tensor(mu)
    sigma = backend.ops.convert_to_tensor(sigma)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mu.dtype, sigma.dtype))
    mu = backend.ops.cast(mu, dtype)
    sigma = backend.ops.cast(sigma, dtype)
    s2 = backend.ops.numpy.square(sigma)
    return backend.ops.numpy.multiply(backend.ops.numpy.expm1(s2), backend.ops.numpy.exp(backend.ops.numpy.add(backend.ops.numpy.multiply(2.0, mu), s2)))''',
    ),
    dict(
        name='cohens_d', module='numpy', signature='group_a, group_b, axis=-1', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring="Cohen's d effect size between two equal-sized samples along `axis`: `(mean(a) - mean(b)) / s_p` with pooled standard deviation `s_p = sqrt((var(a) + var(b)) / 2)` from unbiased (`ddof=1`) variances; `0` where `s_p == 0`.\n\nArguments:\n    group_a: First sample along `axis`.\n    group_b: Second sample, same length along `axis`.\n    axis: Sample axis (default: last).\n\nReturns:\n    Output tensor.",
        ref='(lambda d, v: np.where(v == 0, 0.0, d / np.sqrt(np.where(v == 0, 1.0, v))))(np.mean(x, -1) - np.mean(y, -1), 0.5 * (np.var(x, -1, ddof=1) + np.var(y, -1, ddof=1)))',
        spec='- Dtype: `dtypes.result_type(group_a, group_b)` promoted to float; inputs broadcast.\n- Variance: backend var is population variance; Bessel factor `n / (n - 1)` from `backend.ops.shape`.\n- Autodiff: double where on zero pooled variance (safe value 1) before sqrt and the division.',
        code='''def _cohens_d(group_a, group_b, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cohens_d"):
        return backend.ops.numpy.cohens_d(group_a, group_b, axis=axis)
    group_a = backend.ops.convert_to_tensor(group_a)
    group_b = backend.ops.convert_to_tensor(group_b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(group_a.dtype, group_b.dtype))
    group_a = backend.ops.cast(group_a, dtype)
    group_b = backend.ops.cast(group_b, dtype)
    n = backend.ops.cast(backend.ops.shape(group_a)[axis], dtype)
    bessel = backend.ops.numpy.divide(n, backend.ops.numpy.subtract(n, 1.0))
    difference = backend.ops.numpy.subtract(backend.ops.numpy.mean(group_a, axis=axis), backend.ops.numpy.mean(group_b, axis=axis))
    pooled = backend.ops.numpy.multiply(backend.ops.numpy.multiply(0.5, bessel), backend.ops.numpy.add(backend.ops.numpy.var(group_a, axis=axis), backend.ops.numpy.var(group_b, axis=axis)))
    is_zero = backend.ops.numpy.equal(pooled, 0)
    safe_pooled = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(pooled), pooled)
    value = backend.ops.numpy.divide(difference, backend.ops.numpy.sqrt(safe_pooled))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='probability_to_odds', module='numpy', signature='probability', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Convert a probability `p` in `[0, 1)` to odds in favour, `p / (1 - p)`.\n\nArguments:\n    probability: Probability `p` in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='x / (1.0 - x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `probability`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; finite for p < 1.',
        code='''def _probability_to_odds(probability):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "probability_to_odds"):
        return backend.ops.numpy.probability_to_odds(probability)
    probability = backend.ops.convert_to_tensor(probability)
    dtype = dtypes.promote_to_float_dtype(probability.dtype)
    probability = backend.ops.cast(probability, dtype)
    return backend.ops.numpy.divide(probability, backend.ops.numpy.subtract(1.0, probability))''',
    ),
    dict(
        name='proportion_standard_error', module='numpy', signature='proportion', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Standard error `sqrt(p * (1 - p) / n)` of a sample proportion `p` in `[0, 1]` from `n = 100` trials; exactly `0` at `p == 0` and `p == 1`.\n\nArguments:\n    proportion: Observed proportion `p` in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(x * (1.0 - x) / 100.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `proportion`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where around sqrt so p = 0 and p = 1 have finite gradients.',
        code='''def _proportion_standard_error(proportion):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "proportion_standard_error"):
        return backend.ops.numpy.proportion_standard_error(proportion)
    proportion = backend.ops.convert_to_tensor(proportion)
    dtype = dtypes.promote_to_float_dtype(proportion.dtype)
    proportion = backend.ops.cast(proportion, dtype)
    variance = backend.ops.numpy.divide(backend.ops.numpy.multiply(proportion, backend.ops.numpy.subtract(1.0, proportion)), 100.0)
    positive = backend.ops.numpy.greater(variance, 0)
    safe_var = backend.ops.numpy.where(positive, variance, backend.ops.numpy.ones_like(variance))
    value = backend.ops.numpy.sqrt(safe_var)
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='wilson_lower_bound', module='numpy', signature='proportion', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Lower bound of the 95% Wilson score interval (`z = 1.96`) for an observed proportion `p` from `n = 50` trials: `(p + z**2 / (2 n) - z * sqrt(p * (1 - p) / n + z**2 / (4 n**2))) / (1 + z**2 / n)`.\n\nArguments:\n    proportion: Observed proportion `p` in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='(x + 0.038416 - 1.96 * np.sqrt(x * (1.0 - x) / 50.0 + 0.00038416)) / 1.076832',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `proportion`: ints -> floatx, float16/bfloat16/float64 kept.\n- Constants: `z**2 / (2n) = 0.038416`, `z**2 / (4 n**2) = 0.00038416`, `1 + z**2 / n = 1.076832`.\n- The sqrt argument is >= 0.00038416, so no guard is needed.',
        code='''def _wilson_lower_bound(proportion):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "wilson_lower_bound"):
        return backend.ops.numpy.wilson_lower_bound(proportion)
    proportion = backend.ops.convert_to_tensor(proportion)
    dtype = dtypes.promote_to_float_dtype(proportion.dtype)
    proportion = backend.ops.cast(proportion, dtype)
    variance = backend.ops.numpy.add(backend.ops.numpy.divide(backend.ops.numpy.multiply(proportion, backend.ops.numpy.subtract(1.0, proportion)), 50.0), 0.00038416)
    numerator = backend.ops.numpy.subtract(backend.ops.numpy.add(proportion, 0.038416), backend.ops.numpy.multiply(1.96, backend.ops.numpy.sqrt(variance)))
    return backend.ops.numpy.divide(numerator, 1.076832)''',
    ),
    dict(
        name='logistic_population', module='numpy', signature='t, growth_rate', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Logistic population size `K / (1 + (K - P0) / P0 * exp(-r * t))` with carrying capacity `K = 100` and initial population `P0 = 10`.\n\nArguments:\n    t: Time.\n    growth_rate: Intrinsic growth rate `r`.\n\nReturns:\n    Output tensor.',
        ref='100.0 / (1.0 + 9.0 * np.exp(-x * y))',
        spec='- Dtype: `dtypes.result_type(t, growth_rate)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; the denominator is >= 1.',
        code='''def _logistic_population(t, growth_rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "logistic_population"):
        return backend.ops.numpy.logistic_population(t, growth_rate)
    t = backend.ops.convert_to_tensor(t)
    growth_rate = backend.ops.convert_to_tensor(growth_rate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t.dtype, growth_rate.dtype))
    t = backend.ops.cast(t, dtype)
    growth_rate = backend.ops.cast(growth_rate, dtype)
    return backend.ops.numpy.divide(100.0, backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(9.0, backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.multiply(growth_rate, t))))))''',
    ),
    dict(
        name='gompertz_growth', module='numpy', signature='t, growth_rate', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Gompertz growth curve normalized to its asymptote, `exp(-b * exp(-c * t))`, with displacement `b = 3` and growth rate `c = growth_rate`.\n\nArguments:\n    t: Time.\n    growth_rate: Growth rate `c`.\n\nReturns:\n    Output tensor.',
        ref='np.exp(-3.0 * np.exp(-x * y))',
        spec='- Dtype: `dtypes.result_type(t, growth_rate)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _gompertz_growth(t, growth_rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gompertz_growth"):
        return backend.ops.numpy.gompertz_growth(t, growth_rate)
    t = backend.ops.convert_to_tensor(t)
    growth_rate = backend.ops.convert_to_tensor(growth_rate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t.dtype, growth_rate.dtype))
    t = backend.ops.cast(t, dtype)
    growth_rate = backend.ops.cast(growth_rate, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(-3.0, backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.multiply(growth_rate, t)))))''',
    ),
    dict(
        name='exponential_smoothing', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Exponential moving average along the last axis seeded with the first sample: `y[0] = x[0]` and `y[n] = 0.3 * x[n] + 0.7 * y[n - 1]` (smoothing factor 0.3).\n\nArguments:\n    x: Series along the last axis.\n\nReturns:\n    Output tensor.',
        ref='sp.signal.lfilter([0.3], [1.0, -0.7], x, axis=-1, zi=0.7 * x[..., :1])[0]',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Closed form: `y[n] = 0.7**n * cumsum(w_k * 0.7**-k * x_k)` with `w_0 = 1`, `w_k = 0.3`; static length.\n- Symbolic/JIT: arange over `backend.ops.shape(x)[-1]`, cumsum along the last axis (no Python loop).',
        code='''def _exponential_smoothing(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exponential_smoothing"):
        return backend.ops.numpy.exponential_smoothing(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    n = backend.ops.shape(x)[-1]
    steps = backend.ops.numpy.arange(n, dtype=dtype)
    decay = backend.ops.numpy.exp(backend.ops.numpy.multiply(steps, python_math.log(0.7)))
    weights = backend.ops.numpy.where(backend.ops.numpy.equal(steps, 0), backend.ops.numpy.ones_like(steps), backend.ops.numpy.full_like(steps, 0.3))
    scaled = backend.ops.numpy.multiply(x, backend.ops.numpy.divide(weights, decay))
    return backend.ops.numpy.multiply(backend.ops.numpy.cumsum(scaled, axis=-1), decay)''',
    ),
    dict(
        name='weibull_survival', module='numpy', signature='t, shape_k', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Weibull survival function `S(t) = exp(-(t / lambda)**k)` with unit scale `lambda = 1`, for `t > 0` and shape `k > 0`.\n\nArguments:\n    t: Time (> 0).\n    shape_k: Shape parameter `k` (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.exp(-np.power(x, y))',
        spec='- Dtype: `dtypes.result_type(t, shape_k)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive base keeps the power smooth.',
        code='''def _weibull_survival(t, shape_k):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "weibull_survival"):
        return backend.ops.numpy.weibull_survival(t, shape_k)
    t = backend.ops.convert_to_tensor(t)
    shape_k = backend.ops.convert_to_tensor(shape_k)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t.dtype, shape_k.dtype))
    t = backend.ops.cast(t, dtype)
    shape_k = backend.ops.cast(shape_k, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.power(t, shape_k)))''',
    ),
    dict(
        name='student_t3_pdf', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring="Probability density of Student's t distribution with 3 degrees of freedom: `Gamma(2) / (sqrt(3 * pi) * Gamma(3 / 2)) * (1 + x**2 / 3)**-2`.\n\nArguments:\n    x: Point at which to evaluate the density.\n\nReturns:\n    Output tensor.",
        ref='sp.stats.t.pdf(x, 3)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Normalizer `2 / (pi * sqrt(3)) = 0.3675525969478614`; elementwise, tails go to 0 at +-inf.',
        code='''def _student_t3_pdf(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "student_t3_pdf"):
        return backend.ops.numpy.student_t3_pdf(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    base = backend.ops.numpy.add(1.0, backend.ops.numpy.divide(backend.ops.numpy.square(x), 3.0))
    return backend.ops.numpy.divide(0.3675525969478614, backend.ops.numpy.square(base))''',
    ),
    dict(
        name='gaussian_kl_to_standard', module='numpy', signature='mu, log_var', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='KL divergence `KL(N(mu, exp(log_var)) || N(0, 1)) = 0.5 * (exp(log_var) + mu**2 - 1 - log_var)` per element (the VAE latent penalty).\n\nArguments:\n    mu: Posterior mean.\n    log_var: Log of the posterior variance.\n\nReturns:\n    Output tensor.',
        ref='0.5 * (np.exp(y) + np.square(x) - 1.0 - y)',
        spec='- Dtype: `dtypes.result_type(mu, log_var)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _gaussian_kl_to_standard(mu, log_var):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gaussian_kl_to_standard"):
        return backend.ops.numpy.gaussian_kl_to_standard(mu, log_var)
    mu = backend.ops.convert_to_tensor(mu)
    log_var = backend.ops.convert_to_tensor(log_var)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mu.dtype, log_var.dtype))
    mu = backend.ops.cast(mu, dtype)
    log_var = backend.ops.cast(log_var, dtype)
    return backend.ops.numpy.multiply(0.5, backend.ops.numpy.subtract(backend.ops.numpy.add(backend.ops.numpy.exp(log_var), backend.ops.numpy.square(mu)), backend.ops.numpy.add(1.0, log_var)))''',
    ),
    dict(
        name='bayes_posterior_probability', module='numpy', signature='prior, likelihood_ratio', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Posterior probability of a hypothesis from its `prior` probability and the likelihood ratio `P(data | H) / P(data | not H)`: `p * LR / (p * LR + 1 - p)`.\n\nArguments:\n    prior: Prior probability `p` in [0, 1).\n    likelihood_ratio: Likelihood ratio `LR` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='x * y / (x * y + 1.0 - x)',
        spec='- Dtype: `dtypes.result_type(prior, likelihood_ratio)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; the denominator is >= 1 - p > 0.',
        code='''def _bayes_posterior_probability(prior, likelihood_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bayes_posterior_probability"):
        return backend.ops.numpy.bayes_posterior_probability(prior, likelihood_ratio)
    prior = backend.ops.convert_to_tensor(prior)
    likelihood_ratio = backend.ops.convert_to_tensor(likelihood_ratio)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(prior.dtype, likelihood_ratio.dtype))
    prior = backend.ops.cast(prior, dtype)
    likelihood_ratio = backend.ops.cast(likelihood_ratio, dtype)
    joint = backend.ops.numpy.multiply(prior, likelihood_ratio)
    return backend.ops.numpy.divide(joint, backend.ops.numpy.add(joint, backend.ops.numpy.subtract(1.0, prior)))''',
    ),
    dict(
        name='beta_distribution_variance', module='numpy', signature='alpha, beta', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Variance of a Beta(alpha, beta) distribution: `alpha * beta / ((alpha + beta)**2 * (alpha + beta + 1))`.\n\nArguments:\n    alpha: Shape parameter alpha (> 0).\n    beta: Shape parameter beta (> 0).\n\nReturns:\n    Output tensor.',
        ref='x * y / (np.square(x + y) * (x + y + 1.0))',
        spec='- Dtype: `dtypes.result_type(alpha, beta)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _beta_distribution_variance(alpha, beta):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "beta_distribution_variance"):
        return backend.ops.numpy.beta_distribution_variance(alpha, beta)
    alpha = backend.ops.convert_to_tensor(alpha)
    beta = backend.ops.convert_to_tensor(beta)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(alpha.dtype, beta.dtype))
    alpha = backend.ops.cast(alpha, dtype)
    beta = backend.ops.cast(beta, dtype)
    total = backend.ops.numpy.add(alpha, beta)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(alpha, beta), backend.ops.numpy.multiply(backend.ops.numpy.square(total), backend.ops.numpy.add(total, 1.0)))''',
    ),
    dict(
        name='laplace_cdf_std', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Cumulative distribution function of the standard Laplace distribution: `0.5 * exp(x)` for `x < 0` and `1 - 0.5 * exp(-x)` otherwise.\n\nArguments:\n    x: Point at which to evaluate the CDF.\n\nReturns:\n    Output tensor.',
        ref='np.where(x < 0, 0.5 * np.exp(x), 1.0 - 0.5 * np.exp(-x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: each branch only sees its own half-line (double where), so the unused exp cannot overflow.\n- Edges: NaN takes the upper branch and propagates.',
        code='''def _laplace_cdf_std(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "laplace_cdf_std"):
        return backend.ops.numpy.laplace_cdf_std(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    is_negative = backend.ops.numpy.less(x, 0)
    safe_neg = backend.ops.numpy.where(is_negative, x, backend.ops.numpy.zeros_like(x))
    safe_pos = backend.ops.numpy.where(is_negative, backend.ops.numpy.zeros_like(x), x)
    lower = backend.ops.numpy.multiply(0.5, backend.ops.numpy.exp(safe_neg))
    upper = backend.ops.numpy.subtract(1.0, backend.ops.numpy.multiply(0.5, backend.ops.numpy.exp(backend.ops.numpy.negative(safe_pos))))
    return backend.ops.numpy.where(is_negative, lower, upper)''',
    ),
    dict(
        name='butterworth_attenuation_db', module='numpy', signature='frequency_ratio', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Attenuation (dB) of a 4th-order Butterworth low-pass filter at `frequency_ratio = f / f_c`: `10 * log10(1 + (f / f_c)**8)`.\n\nArguments:\n    frequency_ratio: Frequency over the cutoff frequency (>= 0).\n\nReturns:\n    Output tensor.',
        ref='10.0 * np.log10(1.0 + x**8)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `frequency_ratio`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: log1p in the passband; r**8 by repeated squaring.',
        code='''def _butterworth_attenuation_db(frequency_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "butterworth_attenuation_db"):
        return backend.ops.numpy.butterworth_attenuation_db(frequency_ratio)
    frequency_ratio = backend.ops.convert_to_tensor(frequency_ratio)
    dtype = dtypes.promote_to_float_dtype(frequency_ratio.dtype)
    frequency_ratio = backend.ops.cast(frequency_ratio, dtype)
    r2 = backend.ops.numpy.square(frequency_ratio)
    r8 = backend.ops.numpy.square(backend.ops.numpy.square(r2))
    return backend.ops.numpy.multiply(10.0 / python_math.log(10.0), backend.ops.numpy.log1p(r8))''',
    ),
    dict(
        name='aliased_frequency', module='numpy', signature='frequency, sample_rate', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Apparent frequency after sampling a tone of `frequency` at `sample_rate` (folded into `[0, sample_rate / 2]`): `|f - fs * floor(f / fs + 0.5)|`.\n\nArguments:\n    frequency: Tone frequency `f` (> 0).\n    sample_rate: Sampling rate `fs` (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.abs(x - y * np.floor(x / y + 0.5))',
        spec='- Dtype: `dtypes.result_type(frequency, sample_rate)` promoted to float; inputs broadcast.\n- Piecewise linear; floor has zero gradient, so autodiff stays finite.',
        code='''def _aliased_frequency(frequency, sample_rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "aliased_frequency"):
        return backend.ops.numpy.aliased_frequency(frequency, sample_rate)
    frequency = backend.ops.convert_to_tensor(frequency)
    sample_rate = backend.ops.convert_to_tensor(sample_rate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(frequency.dtype, sample_rate.dtype))
    frequency = backend.ops.cast(frequency, dtype)
    sample_rate = backend.ops.cast(sample_rate, dtype)
    cycles = backend.ops.numpy.floor(backend.ops.numpy.add(backend.ops.numpy.divide(frequency, sample_rate), 0.5))
    return backend.ops.numpy.abs(backend.ops.numpy.subtract(frequency, backend.ops.numpy.multiply(sample_rate, cycles)))''',
    ),
    dict(
        name='am_waveform', module='numpy', signature='t', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Amplitude-modulated carrier `(1 + m * cos(w_m * t)) * cos(w_c * t)` with modulation index `m = 0.5`, modulating frequency `w_m = 0.5` rad/s and carrier frequency `w_c = 5` rad/s.\n\nArguments:\n    t: Time (s).\n\nReturns:\n    Output tensor.',
        ref='(1.0 + 0.5 * np.cos(0.5 * x)) * np.cos(5.0 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `t`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise.',
        code='''def _am_waveform(t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "am_waveform"):
        return backend.ops.numpy.am_waveform(t)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(t.dtype)
    t = backend.ops.cast(t, dtype)
    envelope = backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.5, backend.ops.numpy.cos(backend.ops.numpy.multiply(0.5, t))))
    return backend.ops.numpy.multiply(envelope, backend.ops.numpy.cos(backend.ops.numpy.multiply(5.0, t)))''',
    ),
    dict(
        name='sawtooth_wave', module='numpy', signature='t', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Unit-period sawtooth wave `2 * (t - floor(t + 0.5))`, rising from -1 to 1 and equal to 0 at integer `t`.\n\nArguments:\n    t: Time in periods.\n\nReturns:\n    Output tensor.',
        ref='2.0 * (x - np.floor(x + 0.5))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `t`: ints -> floatx, float16/bfloat16/float64 kept.\n- Piecewise linear; floor has zero gradient, so the slope is 2 almost everywhere.',
        code='''def _sawtooth_wave(t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sawtooth_wave"):
        return backend.ops.numpy.sawtooth_wave(t)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(t.dtype)
    t = backend.ops.cast(t, dtype)
    return backend.ops.numpy.multiply(2.0, backend.ops.numpy.subtract(t, backend.ops.numpy.floor(backend.ops.numpy.add(t, 0.5))))''',
    ),
    dict(
        name='triangle_wave', module='numpy', signature='t', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Unit-period triangle wave `1 - 4 * |t - floor(t + 0.5)|`, equal to 1 at integer `t` and -1 at half-integers.\n\nArguments:\n    t: Time in periods.\n\nReturns:\n    Output tensor.',
        ref='1.0 - 4.0 * np.abs(x - np.floor(x + 0.5))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `t`: ints -> floatx, float16/bfloat16/float64 kept.\n- Piecewise linear; abs and floor have finite (sub)gradients.',
        code='''def _triangle_wave(t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "triangle_wave"):
        return backend.ops.numpy.triangle_wave(t)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(t.dtype)
    t = backend.ops.cast(t, dtype)
    phase = backend.ops.numpy.subtract(t, backend.ops.numpy.floor(backend.ops.numpy.add(t, 0.5)))
    return backend.ops.numpy.subtract(1.0, backend.ops.numpy.multiply(4.0, backend.ops.numpy.abs(phase)))''',
    ),
    dict(
        name='ricker_wavelet', module='numpy', signature='t', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Ricker (Mexican-hat) wavelet with unit width: `2 / (sqrt(3) * pi**0.25) * (1 - t**2) * exp(-t**2 / 2)`.\n\nArguments:\n    t: Time (in units of the wavelet width).\n\nReturns:\n    Output tensor.',
        ref='0.8673250705840776 * (1.0 - np.square(x)) * np.exp(-0.5 * np.square(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `t`: ints -> floatx, float16/bfloat16/float64 kept.\n- Normalizer `2 / (sqrt(3) * pi**0.25) = 0.8673250705840776`; elementwise.',
        code='''def _ricker_wavelet(t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ricker_wavelet"):
        return backend.ops.numpy.ricker_wavelet(t)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(t.dtype)
    t = backend.ops.cast(t, dtype)
    t2 = backend.ops.numpy.square(t)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(0.8673250705840776, backend.ops.numpy.subtract(1.0, t2)), backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.5, t2)))''',
    ),
    dict(
        name='linear_chirp', module='numpy', signature='t', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Linear chirp `sin(2 * pi * (f0 * t + k * t**2 / 2))` with start frequency `f0 = 0.25 Hz` and chirp rate `k = 0.1 Hz/s`.\n\nArguments:\n    t: Time (s).\n\nReturns:\n    Output tensor.',
        ref='np.sin(2.0 * np.pi * (0.25 * x + 0.05 * np.square(x)))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `t`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; instantaneous phase in cycles, then scaled by 2 pi.',
        code='''def _linear_chirp(t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "linear_chirp"):
        return backend.ops.numpy.linear_chirp(t)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(t.dtype)
    t = backend.ops.cast(t, dtype)
    phase = backend.ops.numpy.add(backend.ops.numpy.multiply(0.25, t), backend.ops.numpy.multiply(0.05, backend.ops.numpy.square(t)))
    return backend.ops.numpy.sin(backend.ops.numpy.multiply(2.0 * python_math.pi, phase))''',
    ),
    dict(
        name='rapp_amplifier_output', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Rapp solid-state power-amplifier model with unit saturation amplitude and smoothness `p = 3`: `x / (1 + |x|**6)**(1/6)`. The output saturates to `sign(x)`; `x = +-inf` gives `+-1`.\n\nArguments:\n    x: Input amplitude.\n\nReturns:\n    Output tensor.',
        ref='np.where(np.abs(x) <= 1.0, x / (1.0 + np.abs(x)**6) ** (1.0 / 6.0), np.sign(x) * (1.0 + np.abs(np.where(np.abs(x) <= 1.0, 2.0, x))**-6.0) ** (-1.0 / 6.0))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Stability: for |x| > 1 use `sign(x) * (1 + |x|**-6)**(-1/6)` so |x|**6 never overflows (inf -> +-1).\n- Autodiff: double where keeps each branch on its own domain; NaN propagates through the core branch.',
        code='''def _rapp_amplifier_output(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rapp_amplifier_output"):
        return backend.ops.numpy.rapp_amplifier_output(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    magnitude = backend.ops.numpy.abs(x)
    large = backend.ops.numpy.greater(magnitude, 1.0)
    safe_x = backend.ops.numpy.where(large, backend.ops.numpy.zeros_like(x), x)
    core = backend.ops.numpy.divide(safe_x, backend.ops.numpy.power(backend.ops.numpy.add(1.0, backend.ops.numpy.power(backend.ops.numpy.abs(safe_x), 6.0)), 1.0 / 6.0))
    safe_mag = backend.ops.numpy.where(large, magnitude, backend.ops.numpy.full_like(magnitude, 2.0))
    tail = backend.ops.numpy.power(backend.ops.numpy.add(1.0, backend.ops.numpy.power(safe_mag, -6.0)), -1.0 / 6.0)
    tail = backend.ops.numpy.where(backend.ops.numpy.less(x, 0), backend.ops.numpy.negative(tail), tail)
    return backend.ops.numpy.where(large, tail, core)''',
    ),
    dict(
        name='a_law_compress', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='A-law companding (ITU-T G.711, `A = 87.6`): `sign(x) * A * |x| / (1 + ln(A))` for `|x| < 1 / A`, else `sign(x) * (1 + ln(A * |x|)) / (1 + ln(A))`.\n\nArguments:\n    x: Normalized signal, typically in [-1, 1].\n\nReturns:\n    Output tensor.',
        ref='np.sign(x) * np.where(np.abs(x) < 1.0 / 87.6, 87.6 * np.abs(x), 1.0 + np.log(87.6 * np.where(np.abs(x) < 1.0 / 87.6, 1.0, np.abs(x)))) / (1.0 + np.log(87.6))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- `1 + ln(87.6) = 5.472780997942346`.\n- Autodiff: double where so log(0) never enters the graph near x = 0; sign applied with where (NaN-safe).',
        code='''def _a_law_compress(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "a_law_compress"):
        return backend.ops.numpy.a_law_compress(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    magnitude = backend.ops.numpy.abs(x)
    small = backend.ops.numpy.less(magnitude, 1.0 / 87.6)
    safe_mag = backend.ops.numpy.where(small, backend.ops.numpy.ones_like(magnitude), magnitude)
    log_branch = backend.ops.numpy.add(1.0, backend.ops.numpy.log(backend.ops.numpy.multiply(87.6, safe_mag)))
    linear_branch = backend.ops.numpy.multiply(87.6, magnitude)
    compressed = backend.ops.numpy.divide(backend.ops.numpy.where(small, linear_branch, log_branch), 5.472780997942346)
    return backend.ops.numpy.where(backend.ops.numpy.less(x, 0), backend.ops.numpy.negative(compressed), compressed)''',
    ),
    dict(
        name='pre_emphasis_filter', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Speech pre-emphasis filter along the last axis: `y[0] = x[0]` and `y[n] = x[n] - 0.97 * x[n - 1]`.\n\nArguments:\n    x: Signal along the last axis.\n\nReturns:\n    Output tensor.',
        ref='np.concatenate([x[..., :1], x[..., 1:] - 0.97 * x[..., :-1]], axis=-1)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Shapes: roll by one sample, then keep x[0] via an arange mask (no dynamic slicing).',
        code='''def _pre_emphasis_filter(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pre_emphasis_filter"):
        return backend.ops.numpy.pre_emphasis_filter(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    n = backend.ops.shape(x)[-1]
    previous = backend.ops.numpy.roll(x, 1, axis=-1)
    emphasized = backend.ops.numpy.subtract(x, backend.ops.numpy.multiply(0.97, previous))
    is_first = backend.ops.numpy.equal(backend.ops.numpy.arange(n), 0)
    return backend.ops.numpy.where(is_first, x, emphasized)''',
    ),
    dict(
        name='total_harmonic_distortion', module='numpy', signature='amplitudes', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Total harmonic distortion from amplitudes along the last axis, where index 0 is the fundamental and the remaining entries are harmonics: `sqrt(sum(a[1:]**2)) / a[0]`.\n\nArguments:\n    amplitudes: Fundamental followed by harmonic amplitudes (> 0) along the last axis.\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(np.sum(np.square(x[..., 1:]), axis=-1)) / x[..., 0]',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `amplitudes`: ints -> floatx, float16/bfloat16/float64 kept.\n- Shapes: fundamental/harmonics split with an arange mask along the last axis.',
        code='''def _total_harmonic_distortion(amplitudes):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "total_harmonic_distortion"):
        return backend.ops.numpy.total_harmonic_distortion(amplitudes)
    amplitudes = backend.ops.convert_to_tensor(amplitudes)
    dtype = dtypes.promote_to_float_dtype(amplitudes.dtype)
    amplitudes = backend.ops.cast(amplitudes, dtype)
    n = backend.ops.shape(amplitudes)[-1]
    is_fundamental = backend.ops.numpy.equal(backend.ops.numpy.arange(n), 0)
    zeros = backend.ops.numpy.zeros_like(amplitudes)
    fundamental = backend.ops.numpy.sum(backend.ops.numpy.where(is_fundamental, amplitudes, zeros), axis=-1)
    harmonic_power = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.where(is_fundamental, zeros, amplitudes)), axis=-1)
    return backend.ops.numpy.divide(backend.ops.numpy.sqrt(harmonic_power), fundamental)''',
    ),
    dict(
        name='spectral_flatness', module='numpy', signature='power_spectrum, axis=-1', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Spectral flatness (Wiener entropy) of a non-negative power spectrum along `axis`: geometric mean over arithmetic mean, `exp(mean(log(P))) / mean(P)`. A zero bin makes the geometric mean `0`; all-zero slices give `0`.\n\nArguments:\n    power_spectrum: Non-negative power values along `axis`.\n    axis: Frequency axis (default: last).\n\nReturns:\n    Output tensor.',
        ref='(lambda g, a: np.where(a == 0, 0.0, g / np.where(a == 0, 1.0, a)))(np.where(np.any(x == 0, axis=-1), 0.0, np.exp(np.mean(np.log(np.where(x == 0, 1.0, x)), axis=-1))), np.mean(x, axis=-1))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `power_spectrum`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where so log(0) never enters the graph; zero bins force the geometric mean to 0.\n- Second double where on a zero arithmetic mean.',
        code='''def _spectral_flatness(power_spectrum, axis=-1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spectral_flatness"):
        return backend.ops.numpy.spectral_flatness(power_spectrum, axis=axis)
    power_spectrum = backend.ops.convert_to_tensor(power_spectrum)
    dtype = dtypes.promote_to_float_dtype(power_spectrum.dtype)
    power_spectrum = backend.ops.cast(power_spectrum, dtype)
    positive = backend.ops.numpy.greater(power_spectrum, 0)
    safe_power = backend.ops.numpy.where(positive, power_spectrum, backend.ops.numpy.ones_like(power_spectrum))
    log_mean = backend.ops.numpy.mean(backend.ops.numpy.log(safe_power), axis=axis)
    has_zero = backend.ops.numpy.any(backend.ops.numpy.logical_not(positive), axis=axis)
    geometric = backend.ops.numpy.where(has_zero, backend.ops.numpy.zeros_like(log_mean), backend.ops.numpy.exp(log_mean))
    arithmetic = backend.ops.numpy.mean(power_spectrum, axis=axis)
    is_zero = backend.ops.numpy.equal(arithmetic, 0)
    safe_arithmetic = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(arithmetic), arithmetic)
    value = backend.ops.numpy.divide(geometric, safe_arithmetic)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='polygon_interior_angle', module='numpy', signature='num_sides', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Interior angle (radians) of a regular polygon with `n` sides: `(n - 2) * pi / n`.\n\nArguments:\n    num_sides: Number of sides `n` (> 0).\n\nReturns:\n    Output tensor.',
        ref='(x - 2.0) * np.pi / x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `num_sides`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; positive n keeps the division finite.',
        code='''def _polygon_interior_angle(num_sides):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "polygon_interior_angle"):
        return backend.ops.numpy.polygon_interior_angle(num_sides)
    num_sides = backend.ops.convert_to_tensor(num_sides)
    dtype = dtypes.promote_to_float_dtype(num_sides.dtype)
    num_sides = backend.ops.cast(num_sides, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.numpy.subtract(num_sides, 2.0), python_math.pi), num_sides)''',
    ),
    dict(
        name='regular_polygon_area', module='numpy', signature='num_sides, circumradius', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Area of a regular polygon with `n` sides and circumradius `R`: `0.5 * n * R**2 * sin(2 * pi / n)`.\n\nArguments:\n    num_sides: Number of sides `n` (> 0).\n    circumradius: Circumradius `R`.\n\nReturns:\n    Output tensor.',
        ref='0.5 * x * np.square(y) * np.sin(2.0 * np.pi / x)',
        spec='- Dtype: `dtypes.result_type(num_sides, circumradius)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _regular_polygon_area(num_sides, circumradius):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "regular_polygon_area"):
        return backend.ops.numpy.regular_polygon_area(num_sides, circumradius)
    num_sides = backend.ops.convert_to_tensor(num_sides)
    circumradius = backend.ops.convert_to_tensor(circumradius)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(num_sides.dtype, circumradius.dtype))
    num_sides = backend.ops.cast(num_sides, dtype)
    circumradius = backend.ops.cast(circumradius, dtype)
    scale = backend.ops.numpy.multiply(0.5, backend.ops.numpy.multiply(num_sides, backend.ops.numpy.square(circumradius)))
    return backend.ops.numpy.multiply(scale, backend.ops.numpy.sin(backend.ops.numpy.divide(2.0 * python_math.pi, num_sides)))''',
    ),
    dict(
        name='haversine_central_angle', module='numpy', signature='latitude, longitude', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Great-circle central angle (radians) between the point `(0, 0)` and `(latitude, longitude)` (radians) by the haversine formula: `2 * arcsin(sqrt(sin(lat / 2)**2 + cos(lat) * sin(lon / 2)**2))`.\n\nArguments:\n    latitude: Latitude of the second point (radians).\n    longitude: Longitude of the second point (radians).\n\nReturns:\n    Output tensor.',
        ref='2.0 * np.arcsin(np.sqrt(np.square(np.sin(0.5 * x)) + np.cos(x) * np.square(np.sin(0.5 * y))))',
        spec="- Dtype: `dtypes.result_type(latitude, longitude)` promoted to float; inputs broadcast.\n- Autodiff: double where on a zero haversine (coincident points) so sqrt'(0) never enters the graph.\n- Edges: `equal(hav, 0)` (not `hav > 0`) so NaN propagates.",
        code='''def _haversine_central_angle(latitude, longitude):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "haversine_central_angle"):
        return backend.ops.numpy.haversine_central_angle(latitude, longitude)
    latitude = backend.ops.convert_to_tensor(latitude)
    longitude = backend.ops.convert_to_tensor(longitude)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(latitude.dtype, longitude.dtype))
    latitude = backend.ops.cast(latitude, dtype)
    longitude = backend.ops.cast(longitude, dtype)
    hav = backend.ops.numpy.add(backend.ops.numpy.square(backend.ops.numpy.sin(backend.ops.numpy.multiply(0.5, latitude))),
                backend.ops.numpy.multiply(backend.ops.numpy.cos(latitude), backend.ops.numpy.square(backend.ops.numpy.sin(backend.ops.numpy.multiply(0.5, longitude)))))
    is_zero = backend.ops.numpy.equal(hav, 0)
    safe_hav = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(hav), hav)
    value = backend.ops.numpy.multiply(2.0, backend.ops.numpy.arcsin(backend.ops.numpy.sqrt(safe_hav)))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='triangle_side_60deg', module='numpy', signature='side_a, side_b', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Third side of a triangle whose sides `a` and `b` enclose a 60 degree angle, by the law of cosines: `sqrt(a**2 + b**2 - a * b)`; `0` when both sides are `0`.\n\nArguments:\n    side_a: First side `a` (>= 0).\n    side_b: Second side `b` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(np.square(x) + np.square(y) - x * y)',
        spec='- Dtype: `dtypes.result_type(side_a, side_b)` promoted to float; inputs broadcast.\n- Autodiff: double where around sqrt for the degenerate a = b = 0 triangle.',
        code='''def _triangle_side_60deg(side_a, side_b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "triangle_side_60deg"):
        return backend.ops.numpy.triangle_side_60deg(side_a, side_b)
    side_a = backend.ops.convert_to_tensor(side_a)
    side_b = backend.ops.convert_to_tensor(side_b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(side_a.dtype, side_b.dtype))
    side_a = backend.ops.cast(side_a, dtype)
    side_b = backend.ops.cast(side_b, dtype)
    c_squared = backend.ops.numpy.subtract(backend.ops.numpy.add(backend.ops.numpy.square(side_a), backend.ops.numpy.square(side_b)), backend.ops.numpy.multiply(side_a, side_b))
    is_zero = backend.ops.numpy.equal(c_squared, 0)
    safe_c2 = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(c_squared), c_squared)
    value = backend.ops.numpy.sqrt(safe_c2)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='ellipse_perimeter_ramanujan', module='numpy', signature='semi_major, semi_minor', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring="Perimeter of an ellipse from Ramanujan's first approximation: `pi * (3 * (a + b) - sqrt((3 * a + b) * (a + 3 * b)))`; `0` for a degenerate ellipse with `a = b = 0`.\n\nArguments:\n    semi_major: Semi-axis `a` (>= 0).\n    semi_minor: Semi-axis `b` (>= 0).\n\nReturns:\n    Output tensor.",
        ref='np.pi * (3.0 * (x + y) - np.sqrt((3.0 * x + y) * (x + 3.0 * y)))',
        spec='- Dtype: `dtypes.result_type(semi_major, semi_minor)` promoted to float; inputs broadcast.\n- Autodiff: double where around sqrt for a = b = 0.',
        code='''def _ellipse_perimeter_ramanujan(semi_major, semi_minor):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ellipse_perimeter_ramanujan"):
        return backend.ops.numpy.ellipse_perimeter_ramanujan(semi_major, semi_minor)
    semi_major = backend.ops.convert_to_tensor(semi_major)
    semi_minor = backend.ops.convert_to_tensor(semi_minor)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(semi_major.dtype, semi_minor.dtype))
    semi_major = backend.ops.cast(semi_major, dtype)
    semi_minor = backend.ops.cast(semi_minor, dtype)
    product = backend.ops.numpy.multiply(backend.ops.numpy.add(backend.ops.numpy.multiply(3.0, semi_major), semi_minor), backend.ops.numpy.add(semi_major, backend.ops.numpy.multiply(3.0, semi_minor)))
    is_zero = backend.ops.numpy.equal(product, 0)
    safe_product = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(product), product)
    root = backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(product), backend.ops.numpy.sqrt(safe_product))
    return backend.ops.numpy.multiply(python_math.pi, backend.ops.numpy.subtract(backend.ops.numpy.multiply(3.0, backend.ops.numpy.add(semi_major, semi_minor)), root))''',
    ),
    dict(
        name='sphere_volume_from_area', module='numpy', signature='surface_area', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Volume of a sphere with the given surface area: `A**1.5 / (6 * sqrt(pi))` for `A >= 0`.\n\nArguments:\n    surface_area: Surface area `A` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.power(x, 1.5) / (6.0 * np.sqrt(np.pi))',
        spec="- Dtype: `dtypes.promote_to_float_dtype` on `surface_area`: ints -> floatx, float16/bfloat16/float64 kept.\n- `A**1.5 = A * sqrt(A)`; double where so sqrt'(0) never multiplies a zero (NaN gradient) at A = 0.",
        code='''def _sphere_volume_from_area(surface_area):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sphere_volume_from_area"):
        return backend.ops.numpy.sphere_volume_from_area(surface_area)
    surface_area = backend.ops.convert_to_tensor(surface_area)
    dtype = dtypes.promote_to_float_dtype(surface_area.dtype)
    surface_area = backend.ops.cast(surface_area, dtype)
    positive = backend.ops.numpy.greater(surface_area, 0)
    safe_area = backend.ops.numpy.where(positive, surface_area, backend.ops.numpy.ones_like(surface_area))
    value = backend.ops.numpy.divide(backend.ops.numpy.multiply(safe_area, backend.ops.numpy.sqrt(safe_area)), 6.0 * python_math.sqrt(python_math.pi))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='shoelace_polygon_area', module='numpy', signature='x_coords, y_coords', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Area of a simple polygon from vertex coordinates along the last axis (the last vertex joins the first) by the shoelace formula: `0.5 * |sum(x_i * y_{i+1} - x_{i+1} * y_i)|`.\n\nArguments:\n    x_coords: Vertex x coordinates along the last axis.\n    y_coords: Vertex y coordinates along the last axis.\n\nReturns:\n    Output tensor.',
        ref='0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y, axis=-1))',
        spec='- Dtype: `dtypes.result_type(x_coords, y_coords)` promoted to float; inputs broadcast.\n- Shapes: next vertex via roll(-1) along the last axis; reduction over the last axis.',
        code='''def _shoelace_polygon_area(x_coords, y_coords):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "shoelace_polygon_area"):
        return backend.ops.numpy.shoelace_polygon_area(x_coords, y_coords)
    x_coords = backend.ops.convert_to_tensor(x_coords)
    y_coords = backend.ops.convert_to_tensor(y_coords)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x_coords.dtype, y_coords.dtype))
    x_coords = backend.ops.cast(x_coords, dtype)
    y_coords = backend.ops.cast(y_coords, dtype)
    next_x = backend.ops.numpy.roll(x_coords, -1, axis=-1)
    next_y = backend.ops.numpy.roll(y_coords, -1, axis=-1)
    cross_terms = backend.ops.numpy.subtract(backend.ops.numpy.multiply(x_coords, next_y), backend.ops.numpy.multiply(next_x, y_coords))
    return backend.ops.numpy.multiply(0.5, backend.ops.numpy.abs(backend.ops.numpy.sum(cross_terms, axis=-1)))''',
    ),
    dict(
        name='catenary_sag', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Sag of a catenary with parameter `a = 2` at horizontal offset `x` from its lowest point: `a * (cosh(x / a) - 1)`.\n\nArguments:\n    x: Horizontal offset from the lowest point.\n\nReturns:\n    Output tensor.',
        ref='2.0 * (np.cosh(x / 2.0) - 1.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: `a * (cosh(x / a) - 1) = 2 a * sinh(x / (2 a))**2` avoids cancellation near x = 0.',
        code='''def _catenary_sag(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "catenary_sag"):
        return backend.ops.numpy.catenary_sag(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.multiply(4.0, backend.ops.numpy.square(backend.ops.numpy.sinh(backend.ops.numpy.multiply(0.25, x))))''',
    ),
    dict(
        name='circular_segment_area', module='numpy', signature='radius, central_angle', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Area of a circular segment cut off by a chord with central angle `theta` (radians): `r**2 / 2 * (theta - sin(theta))`.\n\nArguments:\n    radius: Circle radius `r` (> 0).\n    central_angle: Central angle `theta` (radians).\n\nReturns:\n    Output tensor.',
        ref='0.5 * np.square(x) * (y - np.sin(y))',
        spec='- Dtype: `dtypes.result_type(radius, central_angle)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting.',
        code='''def _circular_segment_area(radius, central_angle):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "circular_segment_area"):
        return backend.ops.numpy.circular_segment_area(radius, central_angle)
    radius = backend.ops.convert_to_tensor(radius)
    central_angle = backend.ops.convert_to_tensor(central_angle)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(radius.dtype, central_angle.dtype))
    radius = backend.ops.cast(radius, dtype)
    central_angle = backend.ops.cast(central_angle, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(0.5, backend.ops.numpy.square(radius)), backend.ops.numpy.subtract(central_angle, backend.ops.numpy.sin(central_angle)))''',
    ),
    dict(
        name='spheroid_surface_area', module='numpy', signature='equatorial_radius, polar_radius', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring="Surface area of a spheroid with semi-axes `(a, a, c)` from Knud Thomsen's approximation `4 * pi * ((a**(2p) + 2 * a**p * c**p) / 3)**(1 / p)` with `p = 1.6075`.\n\nArguments:\n    equatorial_radius: Equatorial semi-axis `a` (> 0).\n    polar_radius: Polar semi-axis `c` (> 0).\n\nReturns:\n    Output tensor.",
        ref='4.0 * np.pi * ((x**3.215 + 2.0 * x**1.6075 * y**1.6075) / 3.0) ** (1.0 / 1.6075)',
        spec='- Dtype: `dtypes.result_type(equatorial_radius, polar_radius)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive radii keep the fractional powers smooth.',
        code='''def _spheroid_surface_area(equatorial_radius, polar_radius):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spheroid_surface_area"):
        return backend.ops.numpy.spheroid_surface_area(equatorial_radius, polar_radius)
    equatorial_radius = backend.ops.convert_to_tensor(equatorial_radius)
    polar_radius = backend.ops.convert_to_tensor(polar_radius)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(equatorial_radius.dtype, polar_radius.dtype))
    equatorial_radius = backend.ops.cast(equatorial_radius, dtype)
    polar_radius = backend.ops.cast(polar_radius, dtype)
    a_p = backend.ops.numpy.power(equatorial_radius, 1.6075)
    c_p = backend.ops.numpy.power(polar_radius, 1.6075)
    mean_term = backend.ops.numpy.divide(backend.ops.numpy.add(backend.ops.numpy.square(a_p), backend.ops.numpy.multiply(2.0, backend.ops.numpy.multiply(a_p, c_p))), 3.0)
    return backend.ops.numpy.multiply(4.0 * python_math.pi, backend.ops.numpy.power(mean_term, 1.0 / 1.6075))''',
    ),
    dict(
        name='lotka_volterra_prey_rate', module='numpy', signature='prey, predators', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Prey growth rate in the Lotka-Volterra model, `alpha * x - beta * x * y`, with `alpha = 1.1` and `beta = 0.4`.\n\nArguments:\n    prey: Prey population `x` (>= 0).\n    predators: Predator population `y` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='1.1 * x - 0.4 * x * y',
        spec='- Dtype: `dtypes.result_type(prey, predators)` promoted to float; inputs broadcast.\n- Factored as `x * (alpha - beta * y)`; elementwise with broadcasting.',
        code='''def _lotka_volterra_prey_rate(prey, predators):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lotka_volterra_prey_rate"):
        return backend.ops.numpy.lotka_volterra_prey_rate(prey, predators)
    prey = backend.ops.convert_to_tensor(prey)
    predators = backend.ops.convert_to_tensor(predators)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(prey.dtype, predators.dtype))
    prey = backend.ops.cast(prey, dtype)
    predators = backend.ops.cast(predators, dtype)
    return backend.ops.numpy.multiply(prey, backend.ops.numpy.subtract(1.1, backend.ops.numpy.multiply(0.4, predators)))''',
    ),
    dict(
        name='kleiber_metabolic_rate', module='numpy', signature='body_mass', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring="Basal metabolic rate (kcal/day) from Kleiber's law, `70 * M**0.75`, for body mass `M >= 0` in kg.\n\nArguments:\n    body_mass: Body mass `M` (kg, >= 0).\n\nReturns:\n    Output tensor.",
        ref='70.0 * np.power(x, 0.75)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `body_mass`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: d(M**0.75)/dM is infinite at 0; double where (safe M = 1) keeps gradients finite.',
        code='''def _kleiber_metabolic_rate(body_mass):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kleiber_metabolic_rate"):
        return backend.ops.numpy.kleiber_metabolic_rate(body_mass)
    body_mass = backend.ops.convert_to_tensor(body_mass)
    dtype = dtypes.promote_to_float_dtype(body_mass.dtype)
    body_mass = backend.ops.cast(body_mass, dtype)
    positive = backend.ops.numpy.greater(body_mass, 0)
    safe_mass = backend.ops.numpy.where(positive, body_mass, backend.ops.numpy.ones_like(body_mass))
    value = backend.ops.numpy.multiply(70.0, backend.ops.numpy.power(safe_mass, 0.75))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='dubois_body_surface_area', module='numpy', signature='weight, height', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Body surface area (m^2) from the Du Bois formula `0.007184 * W**0.425 * H**0.725` (W in kg, H in cm), with the inputs given as `weight` in units of 100 kg and `height` in metres (both `>= 0`).\n\nArguments:\n    weight: Body weight in units of 100 kg (>= 0).\n    height: Body height in metres (>= 0).\n\nReturns:\n    Output tensor.',
        ref='0.007184 * np.power(100.0 * x, 0.425) * np.power(100.0 * y, 0.725)',
        spec='- Dtype: `dtypes.result_type(weight, height)` promoted to float; inputs broadcast.\n- Autodiff: fractional powers have infinite slope at 0; double where on both inputs.',
        code='''def _dubois_body_surface_area(weight, height):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "dubois_body_surface_area"):
        return backend.ops.numpy.dubois_body_surface_area(weight, height)
    weight = backend.ops.convert_to_tensor(weight)
    height = backend.ops.convert_to_tensor(height)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(weight.dtype, height.dtype))
    weight = backend.ops.cast(weight, dtype)
    height = backend.ops.cast(height, dtype)
    valid = backend.ops.numpy.logical_and(backend.ops.numpy.greater(weight, 0), backend.ops.numpy.greater(height, 0))
    safe_w = backend.ops.numpy.where(valid, weight, backend.ops.numpy.ones_like(weight))
    safe_h = backend.ops.numpy.where(valid, height, backend.ops.numpy.ones_like(height))
    value = backend.ops.numpy.multiply(backend.ops.numpy.multiply(0.007184, backend.ops.numpy.power(backend.ops.numpy.multiply(100.0, safe_w), 0.425)), backend.ops.numpy.power(backend.ops.numpy.multiply(100.0, safe_h), 0.725))
    return backend.ops.numpy.where(valid, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='bateman_oral_concentration', module='numpy', signature='absorption_rate, t', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Plasma concentration after an oral dose in a one-compartment model (Bateman function) with elimination rate `ke = 1` and unit dose/volume: `ka / (ka - ke) * (exp(-ke * t) - exp(-ka * t))`, with its limit `ka * t * exp(-t)` at `ka == ke`. It must stay accurate when `ka` is close to `ke`.\n\nArguments:\n    absorption_rate: Absorption rate constant `ka` (> 0).\n    t: Time since the dose.\n\nReturns:\n    Output tensor.',
        ref='(lambda ka, t: np.where(ka == 1.0, t * np.exp(-t), ka / np.where(ka == 1.0, 2.0, ka - 1.0) * (np.exp(-t) - np.exp(-ka * t))))(x.astype(np.float64), y.astype(np.float64))',
        spec='- Dtype: `dtypes.result_type(absorption_rate, t)` promoted to float; inputs broadcast.\n- Accuracy: `exp(-t) - exp(-ka t) = -exp(-t) * expm1(-(ka - 1) t)` avoids cancellation near ka = 1.\n- Autodiff: double where on ka == 1 (safe gap 1) so 0/0 never enters the graph; the limit uses t.',
        code='''def _bateman_oral_concentration(absorption_rate, t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bateman_oral_concentration"):
        return backend.ops.numpy.bateman_oral_concentration(absorption_rate, t)
    absorption_rate = backend.ops.convert_to_tensor(absorption_rate)
    t = backend.ops.convert_to_tensor(t)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(absorption_rate.dtype, t.dtype))
    absorption_rate = backend.ops.cast(absorption_rate, dtype)
    t = backend.ops.cast(t, dtype)
    rate_gap = backend.ops.numpy.subtract(absorption_rate, 1.0)
    same_rate = backend.ops.numpy.equal(rate_gap, 0)
    safe_gap = backend.ops.numpy.where(same_rate, backend.ops.numpy.ones_like(rate_gap), rate_gap)
    fraction = backend.ops.numpy.divide(backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(backend.ops.numpy.multiply(safe_gap, t)))), safe_gap)
    fraction = backend.ops.numpy.where(same_rate, backend.ops.numpy.add(t, backend.ops.numpy.zeros_like(fraction)), fraction)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(absorption_rate, backend.ops.numpy.exp(backend.ops.numpy.negative(t))), fraction)''',
    ),
    dict(
        name='ghk_flux_factor', module='numpy', signature='voltage_term', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Goldman-Hodgkin-Katz flux factor for potassium (`c_in = 0.14`, `c_out = 0.005` mol/L) as a function of the reduced membrane potential `u = z F V / (R T) >= 0`: `u * (c_in - c_out * exp(-u)) / (1 - exp(-u))`, with its limit `c_in - c_out = 0.135` at `u == 0`.\n\nArguments:\n    voltage_term: Reduced membrane potential `u` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='(lambda u: np.where(u == 0, 0.135, u * (0.14 - 0.005 * np.exp(-u)) / -np.expm1(-np.where(u == 0, 1.0, u))))(x.astype(np.float64))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `voltage_term`: ints -> floatx, float16/bfloat16/float64 kept.\n- Accuracy: `1 - exp(-u)` as `-expm1(-u)`.\n- Autodiff: double where (safe u = 1) so 0/0 never enters the graph; the limit is 0.135.',
        code='''def _ghk_flux_factor(voltage_term):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ghk_flux_factor"):
        return backend.ops.numpy.ghk_flux_factor(voltage_term)
    voltage_term = backend.ops.convert_to_tensor(voltage_term)
    dtype = dtypes.promote_to_float_dtype(voltage_term.dtype)
    voltage_term = backend.ops.cast(voltage_term, dtype)
    is_zero = backend.ops.numpy.equal(voltage_term, 0)
    safe_u = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(voltage_term), voltage_term)
    numerator = backend.ops.numpy.multiply(safe_u, backend.ops.numpy.subtract(0.14, backend.ops.numpy.multiply(0.005, backend.ops.numpy.exp(backend.ops.numpy.negative(safe_u)))))
    value = backend.ops.numpy.divide(numerator, backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.negative(safe_u))))
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.full_like(value, 0.135), value)''',
    ),
    dict(
        name='bazett_corrected_qt', module='numpy', signature='qt_interval, rr_interval', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring="Heart-rate-corrected QT interval by Bazett's formula, `QT / sqrt(RR)`, with the RR interval in seconds.\n\nArguments:\n    qt_interval: Measured QT interval (ms).\n    rr_interval: RR interval (s, > 0).\n\nReturns:\n    Output tensor.",
        ref='x / np.sqrt(y)',
        spec='- Dtype: `dtypes.result_type(qt_interval, rr_interval)` promoted to float; inputs broadcast.\n- Elementwise with broadcasting; positive RR keeps sqrt and the division finite.',
        code='''def _bazett_corrected_qt(qt_interval, rr_interval):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bazett_corrected_qt"):
        return backend.ops.numpy.bazett_corrected_qt(qt_interval, rr_interval)
    qt_interval = backend.ops.convert_to_tensor(qt_interval)
    rr_interval = backend.ops.convert_to_tensor(rr_interval)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(qt_interval.dtype, rr_interval.dtype))
    qt_interval = backend.ops.cast(qt_interval, dtype)
    rr_interval = backend.ops.cast(rr_interval, dtype)
    return backend.ops.numpy.divide(qt_interval, backend.ops.numpy.sqrt(rr_interval))''',
    ),
    dict(
        name='normalized_difference_vegetation_index', module='numpy', signature='near_infrared, red', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Normalized difference vegetation index from non-negative reflectances, `(NIR - Red) / (NIR + Red)`; `0` where both reflectances are `0`.\n\nArguments:\n    near_infrared: Near-infrared reflectance (>= 0).\n    red: Red reflectance (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x + y == 0, 0.0, (x - y) / np.where(x + y == 0, 1.0, x + y))',
        spec='- Dtype: `dtypes.result_type(near_infrared, red)` promoted to float; inputs broadcast.\n- Autodiff: double where on a zero total (safe total 1) so 0/0 never enters the graph.',
        code='''def _normalized_difference_vegetation_index(near_infrared, red):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "normalized_difference_vegetation_index"):
        return backend.ops.numpy.normalized_difference_vegetation_index(near_infrared, red)
    near_infrared = backend.ops.convert_to_tensor(near_infrared)
    red = backend.ops.convert_to_tensor(red)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(near_infrared.dtype, red.dtype))
    near_infrared = backend.ops.cast(near_infrared, dtype)
    red = backend.ops.cast(red, dtype)
    total = backend.ops.numpy.add(near_infrared, red)
    is_zero = backend.ops.numpy.equal(total, 0)
    safe_total = backend.ops.numpy.where(is_zero, backend.ops.numpy.ones_like(total), total)
    value = backend.ops.numpy.divide(backend.ops.numpy.subtract(near_infrared, red), safe_total)
    return backend.ops.numpy.where(is_zero, backend.ops.numpy.zeros_like(value), value)''',
    ),
    dict(
        name='herd_immunity_threshold', module='numpy', signature='basic_reproduction_number', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Herd-immunity threshold `1 - 1 / R0` (fraction immune needed to stop spread) for `R0 > 1`; `0` for `R0 <= 1`.\n\nArguments:\n    basic_reproduction_number: Basic reproduction number `R0` (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 1.0, 1.0 - 1.0 / np.where(x > 1.0, x, 2.0), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `basic_reproduction_number`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where (safe R0 = 2) so 1/0 at R0 = 0 never enters the graph.',
        code='''def _herd_immunity_threshold(basic_reproduction_number):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "herd_immunity_threshold"):
        return backend.ops.numpy.herd_immunity_threshold(basic_reproduction_number)
    basic_reproduction_number = backend.ops.convert_to_tensor(basic_reproduction_number)
    dtype = dtypes.promote_to_float_dtype(basic_reproduction_number.dtype)
    basic_reproduction_number = backend.ops.cast(basic_reproduction_number, dtype)
    spreading = backend.ops.numpy.greater(basic_reproduction_number, 1)
    safe_r0 = backend.ops.numpy.where(spreading, basic_reproduction_number, backend.ops.numpy.full_like(basic_reproduction_number, 2.0))
    value = backend.ops.numpy.subtract(1.0, backend.ops.numpy.divide(1.0, safe_r0))
    return backend.ops.numpy.where(spreading, value, backend.ops.numpy.zeros_like(value))''',
    ),
    dict(
        name='haploid_selection_frequency', module='numpy', signature='allele_frequency', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Allele frequency after one generation of haploid selection with selective advantage `s = 0.1`: `p * (1 + s) / (1 + s * p)`.\n\nArguments:\n    allele_frequency: Current allele frequency `p` in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='1.1 * x / (1.0 + 0.1 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `allele_frequency`: ints -> floatx, float16/bfloat16/float64 kept.\n- Elementwise; the denominator is >= 1.',
        code='''def _haploid_selection_frequency(allele_frequency):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "haploid_selection_frequency"):
        return backend.ops.numpy.haploid_selection_frequency(allele_frequency)
    allele_frequency = backend.ops.convert_to_tensor(allele_frequency)
    dtype = dtypes.promote_to_float_dtype(allele_frequency.dtype)
    allele_frequency = backend.ops.cast(allele_frequency, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(1.1, allele_frequency), backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.1, allele_frequency)))''',
    ),
    dict(
        name='radiocarbon_age', module='numpy', signature='fraction_modern', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Conventional radiocarbon age (years) `-8033 * ln(F)` from the fraction of modern carbon `F` in `[0, 1]` (Libby mean-life 8033 years); `+inf` at `F == 0`.\n\nArguments:\n    fraction_modern: Fraction of modern carbon `F` in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0, -8033.0 * np.log(np.where(x > 0, x, 1.0)), np.inf)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `fraction_modern`: ints -> floatx, float16/bfloat16/float64 kept.\n- Autodiff: double where so log(0) never enters the graph; F = 0 returns +inf with zero gradient.',
        code='''def _radiocarbon_age(fraction_modern):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "radiocarbon_age"):
        return backend.ops.numpy.radiocarbon_age(fraction_modern)
    fraction_modern = backend.ops.convert_to_tensor(fraction_modern)
    dtype = dtypes.promote_to_float_dtype(fraction_modern.dtype)
    fraction_modern = backend.ops.cast(fraction_modern, dtype)
    positive = backend.ops.numpy.greater(fraction_modern, 0)
    safe_f = backend.ops.numpy.where(positive, fraction_modern, backend.ops.numpy.ones_like(fraction_modern))
    value = backend.ops.numpy.multiply(-8033.0, backend.ops.numpy.log(safe_f))
    return backend.ops.numpy.where(positive, value, backend.ops.numpy.full_like(value, float("inf")))''',
    ),
]
