"""Held-out EVALUATION v2 catalog (never used for training): applied science and engineering formulas.

Physics, chemistry, finance, statistics, signal processing, geometry and biology formulas written as
Keras 3 backend-agnostic `_<name>()` helpers. Same task dict format as synth_catalog_heldout.py;
authored by Gemini to the same recipe as held-out v1 (revision 2), committed before any v4 training data;
references verified with synth_build.py (5 gates on numpy, jax, mlx, openvino). Tasks removed before use are
listed with reasons in data/heldout_v2_exclusions.json.
About 30% of the tasks have singular points that need double-`where` guards.
"""

TASKS = [
    # --- PHYSICS (28) ---
    dict(
        name='escape_velocity_planet', module='numpy', signature='mass, radius', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Gravitational escape velocity `sqrt(2 * G * mass / radius)` in m/s with `G = 6.6743e-11` m^3 kg^-1 s^-2.\n\nArguments:\n    mass: Planet mass (kg, > 0).\n    radius: Planet radius (m, > 0).\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(1.33486e-10 * x / y)',
        spec='- Dtype: `dtypes.result_type(mass, radius)` promoted to float; inputs broadcast.\n- Elementwise; both inputs are positive.',
        code='''def _escape_velocity_planet(mass, radius):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "escape_velocity_planet"):
        return backend.ops.numpy.escape_velocity_planet(mass, radius)
    mass = backend.ops.convert_to_tensor(mass)
    radius = backend.ops.convert_to_tensor(radius)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mass.dtype, radius.dtype))
    mass = backend.ops.cast(mass, dtype)
    radius = backend.ops.cast(radius, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(backend.ops.numpy.multiply(1.33486e-10, mass), radius))''',
    ),
    dict(
        name='orbital_circular_speed', module='numpy', signature='mu, radius', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Circular orbital speed `sqrt(mu / radius)` for standard gravitational parameter `mu` and orbital radius `radius`.\n\nArguments:\n    mu: Standard gravitational parameter (m^3/s^2, > 0).\n    radius: Orbital radius (m, > 0).\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(x / y)',
        spec='- Dtype: `dtypes.result_type(mu, radius)` promoted to float; inputs broadcast.\n- Elementwise; both inputs are positive.',
        code='''def _orbital_circular_speed(mu, radius):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "orbital_circular_speed"):
        return backend.ops.numpy.orbital_circular_speed(mu, radius)
    mu = backend.ops.convert_to_tensor(mu)
    radius = backend.ops.convert_to_tensor(radius)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mu.dtype, radius.dtype))
    mu = backend.ops.cast(mu, dtype)
    radius = backend.ops.cast(radius, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(mu, radius))''',
    ),
    dict(
        name='vis_viva_speed_sq', module='numpy', signature='r, a', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Specific orbital speed squared in (km/s)^2: `mu * (2 / r - 1 / a)` with Earth `mu = 398.6004418` (10^3 km^3/s^2) and radii in 10^3 km.\n\nArguments:\n    r: Current orbital radius (10^3 km, > 0).\n    a: Semi-major axis (10^3 km, > 0).\n\nReturns:\n    Output tensor.',
        ref='398.6004418 * (2.0 / x - 1.0 / y)',
        spec='- Dtype: `dtypes.result_type(r, a)` promoted to float; inputs broadcast.\n- Elementwise; both inputs are positive.',
        code='''def _vis_viva_speed_sq(r, a):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "vis_viva_speed_sq"):
        return backend.ops.numpy.vis_viva_speed_sq(r, a)
    r = backend.ops.convert_to_tensor(r)
    a = backend.ops.convert_to_tensor(a)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(r.dtype, a.dtype))
    r = backend.ops.cast(r, dtype)
    a = backend.ops.cast(a, dtype)
    diff = backend.ops.numpy.subtract(backend.ops.numpy.divide(2.0, r), backend.ops.numpy.divide(1.0, a))
    return backend.ops.numpy.multiply(398.6004418, diff)''',
    ),
    dict(
        name='schwarzschild_radius', module='numpy', signature='mass', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Schwarzschild radius `2 * G * mass / c^2` in meters (`2*G/c^2 = 1.485232e-27` m/kg).\n\nArguments:\n    mass: Object mass (kg, >= 0).\n\nReturns:\n    Output tensor.',
        ref='1.485232e-27 * x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `mass`.\n- Elementwise linear scaling.',
        code='''def _schwarzschild_radius(mass):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "schwarzschild_radius"):
        return backend.ops.numpy.schwarzschild_radius(mass)
    mass = backend.ops.convert_to_tensor(mass)
    dtype = dtypes.promote_to_float_dtype(mass.dtype)
    mass = backend.ops.cast(mass, dtype)
    return backend.ops.numpy.multiply(1.485232e-27, mass)''',
    ),
    dict(
        name='wien_peak_wavelength', module='numpy', signature='temperature', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Wien displacement peak wavelength `b / temperature` in meters with `b = 2.897771955e-3` m*K.\n\nArguments:\n    temperature: Absolute blackbody temperature (K, > 0).\n\nReturns:\n    Output tensor.',
        ref='2.897771955e-3 / x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `temperature`.\n- Elementwise; `temperature > 0`.',
        code='''def _wien_peak_wavelength(temperature):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "wien_peak_wavelength"):
        return backend.ops.numpy.wien_peak_wavelength(temperature)
    temperature = backend.ops.convert_to_tensor(temperature)
    dtype = dtypes.promote_to_float_dtype(temperature.dtype)
    temperature = backend.ops.cast(temperature, dtype)
    return backend.ops.numpy.divide(2.897771955e-3, temperature)''',
    ),
    dict(
        name='de_broglie_wavelength_rel', module='numpy', signature='kinetic_ev', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Non-relativistic electron de Broglie wavelength in nm: `1.226425 / sqrt(kinetic_ev)` for `kinetic_ev > 0`, and `0` at `kinetic_ev == 0`.\n\nArguments:\n    kinetic_ev: Electron kinetic energy (eV, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, 1.226425 / np.sqrt(np.where(x > 0.0, x, 1.0)), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `kinetic_ev`.\n- Singular at `kinetic_ev == 0`: uses double-`where` guard returning 0.',
        code='''def _de_broglie_wavelength_rel(kinetic_ev):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "de_broglie_wavelength_rel"):
        return backend.ops.numpy.de_broglie_wavelength_rel(kinetic_ev)
    kinetic_ev = backend.ops.convert_to_tensor(kinetic_ev)
    dtype = dtypes.promote_to_float_dtype(kinetic_ev.dtype)
    kinetic_ev = backend.ops.cast(kinetic_ev, dtype)
    pos = backend.ops.numpy.greater(kinetic_ev, 0.0)
    safe_e = backend.ops.numpy.where(pos, kinetic_ev, backend.ops.numpy.ones_like(kinetic_ev))
    val = backend.ops.numpy.divide(1.226425, backend.ops.numpy.sqrt(safe_e))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='photoelectric_max_ke', module='numpy', signature='frequency_hz, work_function_ev', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Maximum photoelectron kinetic energy in eV: `max(0, h_ev * frequency_hz - work_function_ev)` with `h_ev = 4.135667696e-15` eV*s.\n\nArguments:\n    frequency_hz: Incident photon frequency (Hz, >= 0).\n    work_function_ev: Surface work function (eV, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.maximum(0.0, 4.135667696e-15 * x - y)',
        spec='- Dtype: `dtypes.result_type(frequency_hz, work_function_ev)` promoted to float.\n- Clamped at 0 below threshold frequency.',
        code='''def _photoelectric_max_ke(frequency_hz, work_function_ev):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "photoelectric_max_ke"):
        return backend.ops.numpy.photoelectric_max_ke(frequency_hz, work_function_ev)
    frequency_hz = backend.ops.convert_to_tensor(frequency_hz)
    work_function_ev = backend.ops.convert_to_tensor(work_function_ev)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(frequency_hz.dtype, work_function_ev.dtype))
    frequency_hz = backend.ops.cast(frequency_hz, dtype)
    work_function_ev = backend.ops.cast(work_function_ev, dtype)
    diff = backend.ops.numpy.subtract(backend.ops.numpy.multiply(4.135667696e-15, frequency_hz), work_function_ev)
    return backend.ops.numpy.maximum(diff, backend.ops.numpy.zeros_like(diff))''',
    ),
    dict(
        name='bragg_diffraction_wavelength', module='numpy', signature='d_spacing, theta_rad', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='First-order Bragg diffraction wavelength `2 * d_spacing * sin(theta_rad)`.\n\nArguments:\n    d_spacing: Crystal lattice spacing (>= 0).\n    theta_rad: Glancing angle in radians (>= 0).\n\nReturns:\n    Output tensor.',
        ref='2.0 * x * np.sin(y)',
        spec='- Dtype: `dtypes.result_type(d_spacing, theta_rad)` promoted to float; inputs broadcast.\n- Elementwise trigonometric product.',
        code='''def _bragg_diffraction_wavelength(d_spacing, theta_rad):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bragg_diffraction_wavelength"):
        return backend.ops.numpy.bragg_diffraction_wavelength(d_spacing, theta_rad)
    d_spacing = backend.ops.convert_to_tensor(d_spacing)
    theta_rad = backend.ops.convert_to_tensor(theta_rad)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(d_spacing.dtype, theta_rad.dtype))
    d_spacing = backend.ops.cast(d_spacing, dtype)
    theta_rad = backend.ops.cast(theta_rad, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(2.0, d_spacing), backend.ops.numpy.sin(theta_rad))''',
    ),
    dict(
        name='brewster_angle_rad', module='numpy', signature='n1, n2', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Brewster polarization angle `arctan(n2 / n1)` in radians for light passing from medium `n1` to `n2`.\n\nArguments:\n    n1: Refractive index of incident medium (> 0).\n    n2: Refractive index of transmitting medium (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.arctan(y / x)',
        spec='- Dtype: `dtypes.result_type(n1, n2)` promoted to float; inputs broadcast.\n- Elementwise; both indices are positive.',
        code='''def _brewster_angle_rad(n1, n2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "brewster_angle_rad"):
        return backend.ops.numpy.brewster_angle_rad(n1, n2)
    n1 = backend.ops.convert_to_tensor(n1)
    n2 = backend.ops.convert_to_tensor(n2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(n1.dtype, n2.dtype))
    n1 = backend.ops.cast(n1, dtype)
    n2 = backend.ops.cast(n2, dtype)
    return backend.ops.numpy.arctan(backend.ops.numpy.divide(n2, n1))''',
    ),
    dict(
        name='diffraction_single_slit_intensity', module='numpy', signature='beta', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Normalized single-slit Fraunhofer diffraction intensity `(sin(beta) / beta)^2`, returning `1.0` at `beta == 0`.\n\nArguments:\n    beta: Phase parameter `(pi * a / lambda) * sin(theta)`.\n\nReturns:\n    Output tensor.',
        ref='np.where(x != 0.0, np.square(np.sin(np.where(x != 0.0, x, 1.0)) / np.where(x != 0.0, x, 1.0)), 1.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `beta`.\n- Singular at `beta == 0`: uses double-`where` guard returning 1.0.',
        code='''def _diffraction_single_slit_intensity(beta):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "diffraction_single_slit_intensity"):
        return backend.ops.numpy.diffraction_single_slit_intensity(beta)
    beta = backend.ops.convert_to_tensor(beta)
    dtype = dtypes.promote_to_float_dtype(beta.dtype)
    beta = backend.ops.cast(beta, dtype)
    nz = backend.ops.numpy.not_equal(beta, 0.0)
    safe_b = backend.ops.numpy.where(nz, beta, backend.ops.numpy.ones_like(beta))
    ratio = backend.ops.numpy.divide(backend.ops.numpy.sin(safe_b), safe_b)
    return backend.ops.numpy.where(nz, backend.ops.numpy.square(ratio), backend.ops.numpy.ones_like(ratio))''',
    ),
    dict(
        name='rayleigh_scattering_factor', module='numpy', signature='wavelength_um', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Relative Rayleigh scattering cross-section `(0.55 / wavelength_um)^4` normalized to 0.55 micrometers.\n\nArguments:\n    wavelength_um: Wavelength in micrometers (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.power(0.55 / x, 4.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `wavelength_um`.\n- Elementwise; `wavelength_um > 0`.',
        code='''def _rayleigh_scattering_factor(wavelength_um):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rayleigh_scattering_factor"):
        return backend.ops.numpy.rayleigh_scattering_factor(wavelength_um)
    wavelength_um = backend.ops.convert_to_tensor(wavelength_um)
    dtype = dtypes.promote_to_float_dtype(wavelength_um.dtype)
    wavelength_um = backend.ops.cast(wavelength_um, dtype)
    ratio = backend.ops.numpy.divide(0.55, wavelength_um)
    sq = backend.ops.numpy.square(ratio)
    return backend.ops.numpy.square(sq)''',
    ),
    dict(
        name='doppler_radar_velocity', module='numpy', signature='freq_shift_hz, carrier_ghz', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Radial target velocity `c * freq_shift_hz / (2 * carrier_ghz * 1e9)` in m/s (`c = 2.99792458e8` m/s).\n\nArguments:\n    freq_shift_hz: Doppler frequency shift (Hz, > 0).\n    carrier_ghz: Radar carrier frequency (GHz, > 0).\n\nReturns:\n    Output tensor.',
        ref='0.149896229 * x / y',
        spec='- Dtype: `dtypes.result_type(freq_shift_hz, carrier_ghz)` promoted to float.\n- Constant `c / (2 * 1e9) = 0.149896229`.',
        code='''def _doppler_radar_velocity(freq_shift_hz, carrier_ghz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "doppler_radar_velocity"):
        return backend.ops.numpy.doppler_radar_velocity(freq_shift_hz, carrier_ghz)
    freq_shift_hz = backend.ops.convert_to_tensor(freq_shift_hz)
    carrier_ghz = backend.ops.convert_to_tensor(carrier_ghz)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(freq_shift_hz.dtype, carrier_ghz.dtype))
    freq_shift_hz = backend.ops.cast(freq_shift_hz, dtype)
    carrier_ghz = backend.ops.cast(carrier_ghz, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(0.149896229, freq_shift_hz), carrier_ghz)''',
    ),
    dict(
        name='carnot_max_efficiency', module='numpy', signature='t_cold, t_hot', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Carnot thermal efficiency `1 - t_cold / t_hot`, clamped to `[0, 1]` when `t_cold > t_hot`.\n\nArguments:\n    t_cold: Cold reservoir temperature (K, > 0).\n    t_hot: Hot reservoir temperature (K, > 0).\n\nReturns:\n    Output tensor.',
        ref='np.maximum(0.0, 1.0 - x / y)',
        spec='- Dtype: `dtypes.result_type(t_cold, t_hot)` promoted to float.\n- Clamped at 0 if `t_cold > t_hot`.',
        code='''def _carnot_max_efficiency(t_cold, t_hot):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "carnot_max_efficiency"):
        return backend.ops.numpy.carnot_max_efficiency(t_cold, t_hot)
    t_cold = backend.ops.convert_to_tensor(t_cold)
    t_hot = backend.ops.convert_to_tensor(t_hot)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t_cold.dtype, t_hot.dtype))
    t_cold = backend.ops.cast(t_cold, dtype)
    t_hot = backend.ops.cast(t_hot, dtype)
    eff = backend.ops.numpy.subtract(1.0, backend.ops.numpy.divide(t_cold, t_hot))
    return backend.ops.numpy.maximum(eff, backend.ops.numpy.zeros_like(eff))''',
    ),
    dict(
        name='ideal_gas_rms_speed', module='numpy', signature='temperature, molar_mass', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Root-mean-square speed of ideal gas molecules `sqrt(3 * R * temperature / molar_mass)` with `R = 8.314462618` J/(mol*K).\n\nArguments:\n    temperature: Gas temperature (K, > 0).\n    molar_mass: Molar mass (kg/mol, > 0).\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(24.943387854 * x / y)',
        spec='- Dtype: `dtypes.result_type(temperature, molar_mass)` promoted to float.\n- Constant `3 * R = 24.943387854`.',
        code='''def _ideal_gas_rms_speed(temperature, molar_mass):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ideal_gas_rms_speed"):
        return backend.ops.numpy.ideal_gas_rms_speed(temperature, molar_mass)
    temperature = backend.ops.convert_to_tensor(temperature)
    molar_mass = backend.ops.convert_to_tensor(molar_mass)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(temperature.dtype, molar_mass.dtype))
    temperature = backend.ops.cast(temperature, dtype)
    molar_mass = backend.ops.cast(molar_mass, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(backend.ops.numpy.multiply(24.943387854, temperature), molar_mass))''',
    ),
    dict(
        name='sutherland_air_viscosity', module='numpy', signature='temperature', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Dynamic viscosity of air (Pa*s) by Sutherland law: `1.458e-6 * T^1.5 / (T + 110.4)`.\n\nArguments:\n    temperature: Air temperature (K, > 0).\n\nReturns:\n    Output tensor.',
        ref='1.458e-6 * np.power(x, 1.5) / (x + 110.4)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `temperature`.\n- Elementwise; `temperature > 0`.',
        code='''def _sutherland_air_viscosity(temperature):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sutherland_air_viscosity"):
        return backend.ops.numpy.sutherland_air_viscosity(temperature)
    temperature = backend.ops.convert_to_tensor(temperature)
    dtype = dtypes.promote_to_float_dtype(temperature.dtype)
    temperature = backend.ops.cast(temperature, dtype)
    num = backend.ops.numpy.multiply(1.458e-6, backend.ops.numpy.power(temperature, 1.5))
    den = backend.ops.numpy.add(temperature, 110.4)
    return backend.ops.numpy.divide(num, den)''',
    ),
    dict(
        name='reynolds_pipe_number', module='numpy', signature='velocity, diameter', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Reynolds number in thousands (`Re / 1000`) for water at 20 C (`nu = 1.004` mm^2/s): `velocity * diameter / 1.004`.\n\nArguments:\n    velocity: Mean flow speed (m/s, >= 0).\n    diameter: Pipe inner diameter (mm, >= 0).\n\nReturns:\n    Output tensor.',
        ref='x * y / 1.004',
        spec='- Dtype: `dtypes.result_type(velocity, diameter)` promoted to float.\n- Elementwise.',
        code='''def _reynolds_pipe_number(velocity, diameter):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "reynolds_pipe_number"):
        return backend.ops.numpy.reynolds_pipe_number(velocity, diameter)
    velocity = backend.ops.convert_to_tensor(velocity)
    diameter = backend.ops.convert_to_tensor(diameter)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(velocity.dtype, diameter.dtype))
    velocity = backend.ops.cast(velocity, dtype)
    diameter = backend.ops.cast(diameter, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(velocity, diameter), 1.004)''',
    ),
    dict(
        name='darcy_head_loss', module='numpy', signature='friction_factor, speed', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Darcy-Weisbach head loss per unit L/D (`L/D = 100`, `g = 9.81` m/s^2): `friction_factor * 100 * speed^2 / (2 * 9.81)`.\n\nArguments:\n    friction_factor: Darcy friction factor (>= 0).\n    speed: Flow speed (m/s, >= 0).\n\nReturns:\n    Output tensor.',
        ref='x * np.square(y) * (100.0 / 19.62)',
        spec='- Dtype: `dtypes.result_type(friction_factor, speed)` promoted to float.\n- Constant `100 / (2 * 9.81) = 5.09683995922528`.',
        code='''def _darcy_head_loss(friction_factor, speed):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "darcy_head_loss"):
        return backend.ops.numpy.darcy_head_loss(friction_factor, speed)
    friction_factor = backend.ops.convert_to_tensor(friction_factor)
    speed = backend.ops.convert_to_tensor(speed)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(friction_factor.dtype, speed.dtype))
    friction_factor = backend.ops.cast(friction_factor, dtype)
    speed = backend.ops.cast(speed, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(friction_factor, backend.ops.numpy.square(speed)), 5.09683995922528)''',
    ),
    dict(
        name='stokes_terminal_speed', module='numpy', signature='radius, delta_rho', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Stokes settling speed `2 * 9.81 * delta_rho * radius^2 / (9 * 1e-3)` in water (`mu = 1e-3` Pa*s).\n\nArguments:\n    radius: Sphere radius (m, >= 0).\n    delta_rho: Density excess over fluid (kg/m^3, >= 0).\n\nReturns:\n    Output tensor.',
        ref='2180.0 * y * np.square(x)',
        spec='- Dtype: `dtypes.result_type(radius, delta_rho)` promoted to float.\n- Constant `2 * 9.81 / (9 * 1e-3) = 2180.0`.',
        code='''def _stokes_terminal_speed(radius, delta_rho):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "stokes_terminal_speed"):
        return backend.ops.numpy.stokes_terminal_speed(radius, delta_rho)
    radius = backend.ops.convert_to_tensor(radius)
    delta_rho = backend.ops.convert_to_tensor(delta_rho)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(radius.dtype, delta_rho.dtype))
    radius = backend.ops.cast(radius, dtype)
    delta_rho = backend.ops.cast(delta_rho, dtype)
    return backend.ops.numpy.multiply(2180.0, backend.ops.numpy.multiply(delta_rho, backend.ops.numpy.square(radius)))''',
    ),
    dict(
        name='capillary_rise_height', module='numpy', signature='radius', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Capillary rise height of water in a clean glass tube (`gamma = 0.0728` N/m, `rho = 998` kg/m^3, `cos(theta) = 1`): `2 * gamma / (rho * g * radius)`.\n\nArguments:\n    radius: Tube inner radius (m, > 0).\n\nReturns:\n    Output tensor.',
        ref='1.487171186776395e-5 / x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `radius`.\n- Constant `2 * 0.0728 / (998 * 9.81) = 1.487171186776395e-5`.',
        code='''def _capillary_rise_height(radius):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "capillary_rise_height"):
        return backend.ops.numpy.capillary_rise_height(radius)
    radius = backend.ops.convert_to_tensor(radius)
    dtype = dtypes.promote_to_float_dtype(radius.dtype)
    radius = backend.ops.cast(radius, dtype)
    return backend.ops.numpy.divide(1.487171186776395e-5, radius)''',
    ),
    dict(
        name='acoustic_intensity_transmission', module='numpy', signature='z1, z2', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Normal-incidence acoustic intensity transmission coefficient `4 * z1 * z2 / (z1 + z2)^2`.\n\nArguments:\n    z1: Acoustic impedance of medium 1 (rayl, > 0).\n    z2: Acoustic impedance of medium 2 (rayl, > 0).\n\nReturns:\n    Output tensor.',
        ref='4.0 * x * y / np.square(x + y)',
        spec='- Dtype: `dtypes.result_type(z1, z2)` promoted to float; inputs broadcast.\n- Elementwise; denominator is positive.',
        code='''def _acoustic_intensity_transmission(z1, z2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "acoustic_intensity_transmission"):
        return backend.ops.numpy.acoustic_intensity_transmission(z1, z2)
    z1 = backend.ops.convert_to_tensor(z1)
    z2 = backend.ops.convert_to_tensor(z2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(z1.dtype, z2.dtype))
    z1 = backend.ops.cast(z1, dtype)
    z2 = backend.ops.cast(z2, dtype)
    num = backend.ops.numpy.multiply(4.0, backend.ops.numpy.multiply(z1, z2))
    den = backend.ops.numpy.square(backend.ops.numpy.add(z1, z2))
    return backend.ops.numpy.divide(num, den)''',
    ),
    dict(
        name='helmholtz_resonator_freq', module='numpy', signature='area, volume', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Helmholtz acoustic resonance frequency `(c / (2 * pi)) * sqrt(area / (volume * L_eff))` for `c = 343` m/s and neck `L_eff = 0.05` m.\n\nArguments:\n    area: Neck cross-sectional area (m^2, > 0).\n    volume: Cavity volume (m^3, > 0).\n\nReturns:\n    Output tensor.',
        ref='244.1130682557546 * np.sqrt(x / y)',
        spec='- Dtype: `dtypes.result_type(area, volume)` promoted to float.\n- Constant `(343 / (2*pi)) / sqrt(0.05) = 244.1130682557546`.',
        code='''def _helmholtz_resonator_freq(area, volume):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "helmholtz_resonator_freq"):
        return backend.ops.numpy.helmholtz_resonator_freq(area, volume)
    area = backend.ops.convert_to_tensor(area)
    volume = backend.ops.convert_to_tensor(volume)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(area.dtype, volume.dtype))
    area = backend.ops.cast(area, dtype)
    volume = backend.ops.cast(volume, dtype)
    return backend.ops.numpy.multiply(244.1130682557546, backend.ops.numpy.sqrt(backend.ops.numpy.divide(area, volume)))''',
    ),
    dict(
        name='parallel_plate_capacitance', module='numpy', signature='area, gap', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Vacuum parallel-plate capacitance `eps0 * area / gap` in farads with `eps0 = 8.854187817e-12` F/m.\n\nArguments:\n    area: Plate area (m^2, > 0).\n    gap: Plate separation (m, > 0).\n\nReturns:\n    Output tensor.',
        ref='8.854187817e-12 * x / y',
        spec='- Dtype: `dtypes.result_type(area, gap)` promoted to float.\n- Elementwise.',
        code='''def _parallel_plate_capacitance(area, gap):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "parallel_plate_capacitance"):
        return backend.ops.numpy.parallel_plate_capacitance(area, gap)
    area = backend.ops.convert_to_tensor(area)
    gap = backend.ops.convert_to_tensor(gap)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(area.dtype, gap.dtype))
    area = backend.ops.cast(area, dtype)
    gap = backend.ops.cast(gap, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(8.854187817e-12, area), gap)''',
    ),
    dict(
        name='skin_depth_copper', module='numpy', signature='frequency_hz', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Electromagnetic skin depth in annealed copper (`rho = 1.68e-8` ohm*m, `mu_r = 1`): `0.06521 / sqrt(frequency_hz)` for `frequency_hz > 0`, and `0` at `0`.\n\nArguments:\n    frequency_hz: Signal frequency (Hz, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, 0.06521 / np.sqrt(np.where(x > 0.0, x, 1.0)), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `frequency_hz`.\n- Singular at `frequency_hz == 0`: uses double-`where` guard returning 0.',
        code='''def _skin_depth_copper(frequency_hz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "skin_depth_copper"):
        return backend.ops.numpy.skin_depth_copper(frequency_hz)
    frequency_hz = backend.ops.convert_to_tensor(frequency_hz)
    dtype = dtypes.promote_to_float_dtype(frequency_hz.dtype)
    frequency_hz = backend.ops.cast(frequency_hz, dtype)
    pos = backend.ops.numpy.greater(frequency_hz, 0.0)
    safe_f = backend.ops.numpy.where(pos, frequency_hz, backend.ops.numpy.ones_like(frequency_hz))
    val = backend.ops.numpy.divide(0.06521, backend.ops.numpy.sqrt(safe_f))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='coaxial_impedance_ohm', module='numpy', signature='outer_r, inner_r', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Characteristic impedance of an air-dielectric coaxial cable: `59.9584916 * log(outer_r / inner_r)` ohms.\n\nArguments:\n    outer_r: Outer shield inner radius (> 0).\n    inner_r: Inner conductor radius (> 0).\n\nReturns:\n    Output tensor.',
        ref='59.9584916 * np.log(x / y)',
        spec='- Dtype: `dtypes.result_type(outer_r, inner_r)` promoted to float.\n- Elementwise; both radii positive.',
        code='''def _coaxial_impedance_ohm(outer_r, inner_r):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "coaxial_impedance_ohm"):
        return backend.ops.numpy.coaxial_impedance_ohm(outer_r, inner_r)
    outer_r = backend.ops.convert_to_tensor(outer_r)
    inner_r = backend.ops.convert_to_tensor(inner_r)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(outer_r.dtype, inner_r.dtype))
    outer_r = backend.ops.cast(outer_r, dtype)
    inner_r = backend.ops.cast(inner_r, dtype)
    return backend.ops.numpy.multiply(59.9584916, backend.ops.numpy.log(backend.ops.numpy.divide(outer_r, inner_r)))''',
    ),
    dict(
        name='hall_voltage_slab', module='numpy', signature='current, b_field', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Hall voltage `current * b_field / (n * q * thickness)` for copper strip (`1/(n*q*t) = 7.34e-7` V/(A*T)).\n\nArguments:\n    current: Electric current (A).\n    b_field: Transverse magnetic field (T).\n\nReturns:\n    Output tensor.',
        ref='7.34e-7 * x * y',
        spec='- Dtype: `dtypes.result_type(current, b_field)` promoted to float.\n- Elementwise bilinear product.',
        code='''def _hall_voltage_slab(current, b_field):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hall_voltage_slab"):
        return backend.ops.numpy.hall_voltage_slab(current, b_field)
    current = backend.ops.convert_to_tensor(current)
    b_field = backend.ops.convert_to_tensor(b_field)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(current.dtype, b_field.dtype))
    current = backend.ops.cast(current, dtype)
    b_field = backend.ops.cast(b_field, dtype)
    return backend.ops.numpy.multiply(7.34e-7, backend.ops.numpy.multiply(current, b_field))''',
    ),
    dict(
        name='larmor_precession_freq', module='numpy', signature='b_field', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Proton Larmor precession frequency in MHz: `42.577478518 * b_field`.\n\nArguments:\n    b_field: Magnetic flux density (T, >= 0).\n\nReturns:\n    Output tensor.',
        ref='42.577478518 * x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `b_field`.\n- Elementwise linear scaling.',
        code='''def _larmor_precession_freq(b_field):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "larmor_precession_freq"):
        return backend.ops.numpy.larmor_precession_freq(b_field)
    b_field = backend.ops.convert_to_tensor(b_field)
    dtype = dtypes.promote_to_float_dtype(b_field.dtype)
    b_field = backend.ops.cast(b_field, dtype)
    return backend.ops.numpy.multiply(42.577478518, b_field)''',
    ),
    dict(
        name='blasius_boundary_thickness', module='numpy', signature='distance', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Laminar Blasius 99% boundary-layer thickness `5.0 * sqrt(nu * distance / U)` in meters (`nu = 1.5e-5` m^2/s, `U = 10` m/s).\n\nArguments:\n    distance: Downstream distance from leading edge (m, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, 6.123724356957945e-3 * np.sqrt(np.where(x > 0.0, x, 1.0)), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `distance`.\n- Singular derivative at `distance == 0`: uses double-`where` guard.',
        code='''def _blasius_boundary_thickness(distance):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "blasius_boundary_thickness"):
        return backend.ops.numpy.blasius_boundary_thickness(distance)
    distance = backend.ops.convert_to_tensor(distance)
    dtype = dtypes.promote_to_float_dtype(distance.dtype)
    distance = backend.ops.cast(distance, dtype)
    pos = backend.ops.numpy.greater(distance, 0.0)
    safe_d = backend.ops.numpy.where(pos, distance, backend.ops.numpy.ones_like(distance))
    val = backend.ops.numpy.multiply(6.123724356957945e-3, backend.ops.numpy.sqrt(safe_d))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='froude_channel_number', module='numpy', signature='velocity, depth', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Open-channel Froude number `velocity / sqrt(9.81 * depth)`.\n\nArguments:\n    velocity: Mean flow speed (m/s, > 0).\n    depth: Hydraulic depth (m, > 0).\n\nReturns:\n    Output tensor.',
        ref='x / np.sqrt(9.81 * y)',
        spec='- Dtype: `dtypes.result_type(velocity, depth)` promoted to float.\n- Elementwise; `depth > 0`.',
        code='''def _froude_channel_number(velocity, depth):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "froude_channel_number"):
        return backend.ops.numpy.froude_channel_number(velocity, depth)
    velocity = backend.ops.convert_to_tensor(velocity)
    depth = backend.ops.convert_to_tensor(depth)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(velocity.dtype, depth.dtype))
    velocity = backend.ops.cast(velocity, dtype)
    depth = backend.ops.cast(depth, dtype)
    return backend.ops.numpy.divide(velocity, backend.ops.numpy.sqrt(backend.ops.numpy.multiply(9.81, depth)))''',
    ),

    # --- CHEMISTRY (16) ---
    dict(
        name='clausius_clapeyron_ratio', module='numpy', signature='t1, t2', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Vapor pressure ratio `P2 / P1 = exp(4.89 * (1/t1 - 1/t2))` for water with temperatures in 1000 K (`dH_vap / (1000 R) = 4.89`).\n\nArguments:\n    t1: Reference temperature in 1000 K (> 0).\n    t2: Target temperature in 1000 K (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.exp(4.89 * (1.0 / x - 1.0 / y))',
        spec='- Dtype: `dtypes.result_type(t1, t2)` promoted to float.\n- Elementwise; both temperatures positive.',
        code='''def _clausius_clapeyron_ratio(t1, t2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "clausius_clapeyron_ratio"):
        return backend.ops.numpy.clausius_clapeyron_ratio(t1, t2)
    t1 = backend.ops.convert_to_tensor(t1)
    t2 = backend.ops.convert_to_tensor(t2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t1.dtype, t2.dtype))
    t1 = backend.ops.cast(t1, dtype)
    t2 = backend.ops.cast(t2, dtype)
    diff = backend.ops.numpy.subtract(backend.ops.numpy.divide(1.0, t1), backend.ops.numpy.divide(1.0, t2))
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(4.89, diff))''',
    ),
    dict(
        name='vant_hoff_equilibrium_ratio', module='numpy', signature='t1, t2', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Equilibrium constant ratio `K2 / K1 = exp(6.0 * (1/t2 - 1/t1))` for an exothermic reaction with temperatures in 1000 K (`-dH / (1000 R) = 6.0`).\n\nArguments:\n    t1: Initial temperature in 1000 K (> 0).\n    t2: Final temperature in 1000 K (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.exp(6.0 * (1.0 / y - 1.0 / x))',
        spec='- Dtype: `dtypes.result_type(t1, t2)` promoted to float.\n- Elementwise.',
        code='''def _vant_hoff_equilibrium_ratio(t1, t2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "vant_hoff_equilibrium_ratio"):
        return backend.ops.numpy.vant_hoff_equilibrium_ratio(t1, t2)
    t1 = backend.ops.convert_to_tensor(t1)
    t2 = backend.ops.convert_to_tensor(t2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t1.dtype, t2.dtype))
    t1 = backend.ops.cast(t1, dtype)
    t2 = backend.ops.cast(t2, dtype)
    diff = backend.ops.numpy.subtract(backend.ops.numpy.divide(1.0, t2), backend.ops.numpy.divide(1.0, t1))
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(6.0, diff))''',
    ),
    dict(
        name='gibbs_free_energy_kj', module='numpy', signature='enthalpy_kj, temperature_k', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Gibbs free energy change `enthalpy_kj - temperature_k * dS_kj` in kJ/mol with `dS_kj = 0.125` kJ/(mol*K).\n\nArguments:\n    enthalpy_kj: Enthalpy change (kJ/mol).\n    temperature_k: Temperature (K).\n\nReturns:\n    Output tensor.',
        ref='x - 0.125 * y',
        spec='- Dtype: `dtypes.result_type(enthalpy_kj, temperature_k)` promoted to float.\n- Elementwise.',
        code='''def _gibbs_free_energy_kj(enthalpy_kj, temperature_k):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gibbs_free_energy_kj"):
        return backend.ops.numpy.gibbs_free_energy_kj(enthalpy_kj, temperature_k)
    enthalpy_kj = backend.ops.convert_to_tensor(enthalpy_kj)
    temperature_k = backend.ops.convert_to_tensor(temperature_k)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(enthalpy_kj.dtype, temperature_k.dtype))
    enthalpy_kj = backend.ops.cast(enthalpy_kj, dtype)
    temperature_k = backend.ops.cast(temperature_k, dtype)
    return backend.ops.numpy.subtract(enthalpy_kj, backend.ops.numpy.multiply(0.125, temperature_k))''',
    ),
    dict(
        name='ostwald_dilution_alpha', module='numpy', signature='concentration', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Ostwald degree of dissociation for acetic acid (`Ka = 1.8e-5`): `(-Ka + sqrt(Ka^2 + 4*Ka*c)) / (2*c)` for `c > 0`, returning `1.0` at `c == 0`.\n\nArguments:\n    concentration: Analytical acid molarity (mol/L, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, (-1.8e-5 + np.sqrt(3.24e-10 + 7.2e-5 * np.where(x > 0.0, x, 1.0))) / (2.0 * np.where(x > 0.0, x, 1.0)), 1.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `concentration`.\n- Singular at `concentration == 0`: uses double-`where` guard returning 1.0.',
        code='''def _ostwald_dilution_alpha(concentration):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ostwald_dilution_alpha"):
        return backend.ops.numpy.ostwald_dilution_alpha(concentration)
    concentration = backend.ops.convert_to_tensor(concentration)
    dtype = dtypes.promote_to_float_dtype(concentration.dtype)
    concentration = backend.ops.cast(concentration, dtype)
    pos = backend.ops.numpy.greater(concentration, 0.0)
    safe_c = backend.ops.numpy.where(pos, concentration, backend.ops.numpy.ones_like(concentration))
    disc = backend.ops.numpy.add(3.24e-10, backend.ops.numpy.multiply(7.2e-5, safe_c))
    num = backend.ops.numpy.subtract(backend.ops.numpy.sqrt(disc), 1.8e-5)
    val = backend.ops.numpy.divide(num, backend.ops.numpy.multiply(2.0, safe_c))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.ones_like(val))''',
    ),
    dict(
        name='raoult_vapor_pressure', module='numpy', signature='mole_fraction_a, p_a_pure', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Total vapor pressure of an ideal binary mixture with `p_b_pure = 40.0` kPa: `x_a * p_a_pure + (1 - x_a) * 40.0`.\n\nArguments:\n    mole_fraction_a: Mole fraction of component A in [0, 1].\n    p_a_pure: Pure vapor pressure of A (kPa).\n\nReturns:\n    Output tensor.',
        ref='x * y + (1.0 - x) * 40.0',
        spec='- Dtype: `dtypes.result_type(mole_fraction_a, p_a_pure)` promoted to float.\n- Elementwise.',
        code='''def _raoult_vapor_pressure(mole_fraction_a, p_a_pure):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "raoult_vapor_pressure"):
        return backend.ops.numpy.raoult_vapor_pressure(mole_fraction_a, p_a_pure)
    mole_fraction_a = backend.ops.convert_to_tensor(mole_fraction_a)
    p_a_pure = backend.ops.convert_to_tensor(p_a_pure)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mole_fraction_a.dtype, p_a_pure.dtype))
    mole_fraction_a = backend.ops.cast(mole_fraction_a, dtype)
    p_a_pure = backend.ops.cast(p_a_pure, dtype)
    part_a = backend.ops.numpy.multiply(mole_fraction_a, p_a_pure)
    part_b = backend.ops.numpy.multiply(backend.ops.numpy.subtract(1.0, mole_fraction_a), 40.0)
    return backend.ops.numpy.add(part_a, part_b)''',
    ),
    dict(
        name='osmotic_pressure_atm', module='numpy', signature='molarity, temperature_k', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Van t Hoff osmotic pressure `molarity * 0.082057366 * temperature_k` in atm.\n\nArguments:\n    molarity: Solute molarity (mol/L, >= 0).\n    temperature_k: Temperature (K, >= 0).\n\nReturns:\n    Output tensor.',
        ref='0.082057366 * x * y',
        spec='- Dtype: `dtypes.result_type(molarity, temperature_k)` promoted to float.\n- Elementwise.',
        code='''def _osmotic_pressure_atm(molarity, temperature_k):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "osmotic_pressure_atm"):
        return backend.ops.numpy.osmotic_pressure_atm(molarity, temperature_k)
    molarity = backend.ops.convert_to_tensor(molarity)
    temperature_k = backend.ops.convert_to_tensor(temperature_k)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(molarity.dtype, temperature_k.dtype))
    molarity = backend.ops.cast(molarity, dtype)
    temperature_k = backend.ops.cast(temperature_k, dtype)
    return backend.ops.numpy.multiply(0.082057366, backend.ops.numpy.multiply(molarity, temperature_k))''',
    ),
    dict(
        name='freezing_point_depression', module='numpy', signature='molality', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Aqueous freezing point depression `1.86 * molality` in degrees C (`Kf = 1.86` K*kg/mol).\n\nArguments:\n    molality: Solute molality (mol/kg, >= 0).\n\nReturns:\n    Output tensor.',
        ref='1.86 * x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `molality`.\n- Elementwise.',
        code='''def _freezing_point_depression(molality):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "freezing_point_depression"):
        return backend.ops.numpy.freezing_point_depression(molality)
    molality = backend.ops.convert_to_tensor(molality)
    dtype = dtypes.promote_to_float_dtype(molality.dtype)
    molality = backend.ops.cast(molality, dtype)
    return backend.ops.numpy.multiply(1.86, molality)''',
    ),
    dict(
        name='graham_effusion_ratio', module='numpy', signature='molar_mass_a, molar_mass_b', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Graham law effusion rate ratio `rate_A / rate_B = sqrt(molar_mass_b / molar_mass_a)`.\n\nArguments:\n    molar_mass_a: Molar mass of gas A (g/mol, > 0).\n    molar_mass_b: Molar mass of gas B (g/mol, > 0).\n\nReturns:\n    Output tensor.',
        ref='np.sqrt(y / x)',
        spec='- Dtype: `dtypes.result_type(molar_mass_a, molar_mass_b)` promoted to float.\n- Elementwise.',
        code='''def _graham_effusion_ratio(molar_mass_a, molar_mass_b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "graham_effusion_ratio"):
        return backend.ops.numpy.graham_effusion_ratio(molar_mass_a, molar_mass_b)
    molar_mass_a = backend.ops.convert_to_tensor(molar_mass_a)
    molar_mass_b = backend.ops.convert_to_tensor(molar_mass_b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(molar_mass_a.dtype, molar_mass_b.dtype))
    molar_mass_a = backend.ops.cast(molar_mass_a, dtype)
    molar_mass_b = backend.ops.cast(molar_mass_b, dtype)
    return backend.ops.numpy.sqrt(backend.ops.numpy.divide(molar_mass_b, molar_mass_a))''',
    ),
    dict(
        name='langmuir_adsorption_theta', module='numpy', signature='pressure', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Langmuir surface fractional coverage `(K * pressure) / (1 + K * pressure)` with `K = 2.5` bar^-1.\n\nArguments:\n    pressure: Gas partial pressure (bar, >= 0).\n\nReturns:\n    Output tensor.',
        ref='(2.5 * x) / (1.0 + 2.5 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `pressure`.\n- Elementwise; denominator >= 1.',
        code='''def _langmuir_adsorption_theta(pressure):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "langmuir_adsorption_theta"):
        return backend.ops.numpy.langmuir_adsorption_theta(pressure)
    pressure = backend.ops.convert_to_tensor(pressure)
    dtype = dtypes.promote_to_float_dtype(pressure.dtype)
    pressure = backend.ops.cast(pressure, dtype)
    kp = backend.ops.numpy.multiply(2.5, pressure)
    return backend.ops.numpy.divide(kp, backend.ops.numpy.add(1.0, kp))''',
    ),
    dict(
        name='freundlich_adsorption_q', module='numpy', signature='conc', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Freundlich isotherm loading `3.2 * conc^0.4` for `conc > 0`, returning `0.0` at `conc == 0`.\n\nArguments:\n    conc: Equilibrium solute concentration (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, 3.2 * np.power(np.where(x > 0.0, x, 1.0), 0.4), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `conc`.\n- Singular derivative at `conc == 0`: uses double-`where` guard.',
        code='''def _freundlich_adsorption_q(conc):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "freundlich_adsorption_q"):
        return backend.ops.numpy.freundlich_adsorption_q(conc)
    conc = backend.ops.convert_to_tensor(conc)
    dtype = dtypes.promote_to_float_dtype(conc.dtype)
    conc = backend.ops.cast(conc, dtype)
    pos = backend.ops.numpy.greater(conc, 0.0)
    safe_c = backend.ops.numpy.where(pos, conc, backend.ops.numpy.ones_like(conc))
    val = backend.ops.numpy.multiply(3.2, backend.ops.numpy.power(safe_c, 0.4))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='first_order_half_life', module='numpy', signature='rate_constant', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='First-order reaction half-life `ln(2) / rate_constant` (`ln(2) = 0.6931471805599453`).\n\nArguments:\n    rate_constant: First-order rate constant (> 0).\n\nReturns:\n    Output tensor.',
        ref='0.6931471805599453 / x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `rate_constant`.\n- Elementwise.',
        code='''def _first_order_half_life(rate_constant):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "first_order_half_life"):
        return backend.ops.numpy.first_order_half_life(rate_constant)
    rate_constant = backend.ops.convert_to_tensor(rate_constant)
    dtype = dtypes.promote_to_float_dtype(rate_constant.dtype)
    rate_constant = backend.ops.cast(rate_constant, dtype)
    return backend.ops.numpy.divide(0.6931471805599453, rate_constant)''',
    ),
    dict(
        name='kohlrausch_molar_conductivity', module='numpy', signature='concentration', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Kohlrausch strong-electrolyte molar conductivity `126.4 - 60.2 * sqrt(concentration)` for `concentration > 0`, returning `126.4` at `0`.\n\nArguments:\n    concentration: Molar concentration (mol/L, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, 126.4 - 60.2 * np.sqrt(np.where(x > 0.0, x, 1.0)), 126.4)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `concentration`.\n- Singular derivative at `concentration == 0`: uses double-`where` guard.',
        code='''def _kohlrausch_molar_conductivity(concentration):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kohlrausch_molar_conductivity"):
        return backend.ops.numpy.kohlrausch_molar_conductivity(concentration)
    concentration = backend.ops.convert_to_tensor(concentration)
    dtype = dtypes.promote_to_float_dtype(concentration.dtype)
    concentration = backend.ops.cast(concentration, dtype)
    pos = backend.ops.numpy.greater(concentration, 0.0)
    safe_c = backend.ops.numpy.where(pos, concentration, backend.ops.numpy.ones_like(concentration))
    val = backend.ops.numpy.subtract(126.4, backend.ops.numpy.multiply(60.2, backend.ops.numpy.sqrt(safe_c)))
    lim = backend.ops.numpy.full_like(val, 126.4)
    return backend.ops.numpy.where(pos, val, lim)''',
    ),
    dict(
        name='ionic_strength_binary', module='numpy', signature='molarity_1, molarity_2', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Ionic strength `0.5 * (1^2 * m1 + 2^2 * m2)` for a 1:1 + 2:1 salt mixture.\n\nArguments:\n    molarity_1: Molarity of monovalent species (>= 0).\n    molarity_2: Molarity of divalent species (>= 0).\n\nReturns:\n    Output tensor.',
        ref='0.5 * (x + 4.0 * y)',
        spec='- Dtype: `dtypes.result_type(molarity_1, molarity_2)` promoted to float.\n- Elementwise linear combination.',
        code='''def _ionic_strength_binary(molarity_1, molarity_2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ionic_strength_binary"):
        return backend.ops.numpy.ionic_strength_binary(molarity_1, molarity_2)
    molarity_1 = backend.ops.convert_to_tensor(molarity_1)
    molarity_2 = backend.ops.convert_to_tensor(molarity_2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(molarity_1.dtype, molarity_2.dtype))
    molarity_1 = backend.ops.cast(molarity_1, dtype)
    molarity_2 = backend.ops.cast(molarity_2, dtype)
    return backend.ops.numpy.multiply(0.5, backend.ops.numpy.add(molarity_1, backend.ops.numpy.multiply(4.0, molarity_2)))''',
    ),
    dict(
        name='morse_potential_energy', module='numpy', signature='r_displacement', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Morse interatomic potential `4.5 * (1 - exp(-0.8 * r_displacement))^2` in eV.\n\nArguments:\n    r_displacement: Bond displacement from equilibrium (Angstrom).\n\nReturns:\n    Output tensor.',
        ref='4.5 * np.square(-np.expm1(-0.8 * x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `r_displacement`.\n- Accuracy: uses `-expm1(-0.8 * r_displacement)` for small displacements.',
        code='''def _morse_potential_energy(r_displacement):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "morse_potential_energy"):
        return backend.ops.numpy.morse_potential_energy(r_displacement)
    r_displacement = backend.ops.convert_to_tensor(r_displacement)
    dtype = dtypes.promote_to_float_dtype(r_displacement.dtype)
    r_displacement = backend.ops.cast(r_displacement, dtype)
    term = backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.multiply(-0.8, r_displacement)))
    return backend.ops.numpy.multiply(4.5, backend.ops.numpy.square(term))''',
    ),
    dict(
        name='lennard_jones_potential', module='numpy', signature='r_over_sigma', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Reduced Lennard-Jones 12-6 potential `4 * ((1/u)^12 - (1/u)^6)` where `u = r / sigma`.\n\nArguments:\n    r_over_sigma: Reduced interparticle distance (> 0).\n\nReturns:\n    Output tensor.',
        ref='4.0 * (np.power(1.0 / x, 12.0) - np.power(1.0 / x, 6.0))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `r_over_sigma`.\n- Elementwise.',
        code='''def _lennard_jones_potential(r_over_sigma):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lennard_jones_potential"):
        return backend.ops.numpy.lennard_jones_potential(r_over_sigma)
    r_over_sigma = backend.ops.convert_to_tensor(r_over_sigma)
    dtype = dtypes.promote_to_float_dtype(r_over_sigma.dtype)
    r_over_sigma = backend.ops.cast(r_over_sigma, dtype)
    inv = backend.ops.numpy.divide(1.0, r_over_sigma)
    inv2 = backend.ops.numpy.square(inv)
    inv6 = backend.ops.numpy.multiply(inv2, backend.ops.numpy.square(inv2))
    inv12 = backend.ops.numpy.square(inv6)
    return backend.ops.numpy.multiply(4.0, backend.ops.numpy.subtract(inv12, inv6))''',
    ),
    dict(
        name='butler_volmer_current', module='numpy', signature='overpotential_v', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Symmetric Butler-Volmer electrode current density `2.0 * sinh(1.946 * overpotential_v)` mA/cm^2 for overpotential in 0.1 V units (`alpha=0.5`, `T=298.15 K`).\n\nArguments:\n    overpotential_v: Activation overpotential (0.1 V units).\n\nReturns:\n    Output tensor.',
        ref='2.0 * np.sinh(1.946 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `overpotential_v`.\n- Elementwise hyperbolic sine.',
        code='''def _butler_volmer_current(overpotential_v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "butler_volmer_current"):
        return backend.ops.numpy.butler_volmer_current(overpotential_v)
    overpotential_v = backend.ops.convert_to_tensor(overpotential_v)
    dtype = dtypes.promote_to_float_dtype(overpotential_v.dtype)
    overpotential_v = backend.ops.cast(overpotential_v, dtype)
    return backend.ops.numpy.multiply(2.0, backend.ops.numpy.sinh(backend.ops.numpy.multiply(1.946, overpotential_v)))''',
    ),

    # --- FINANCE (18) ---
    dict(
        name='sharpe_ratio_excess', module='numpy', signature='excess_return, volatility', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Annualized Sharpe ratio `excess_return / volatility` for `volatility > 0`, returning `0.0` when `volatility == 0`.\n\nArguments:\n    excess_return: Mean excess return.\n    volatility: Return standard deviation.\n\nReturns:\n    Output tensor.',
        ref='np.where(y != 0.0, x / np.where(y != 0.0, y, 1.0), 0.0)',
        spec='- Dtype: `dtypes.result_type(excess_return, volatility)` promoted to float.\n- Singular at `volatility == 0`: uses double-`where` guard returning 0.',
        code='''def _sharpe_ratio_excess(excess_return, volatility):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sharpe_ratio_excess"):
        return backend.ops.numpy.sharpe_ratio_excess(excess_return, volatility)
    excess_return = backend.ops.convert_to_tensor(excess_return)
    volatility = backend.ops.convert_to_tensor(volatility)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(excess_return.dtype, volatility.dtype))
    excess_return = backend.ops.cast(excess_return, dtype)
    volatility = backend.ops.cast(volatility, dtype)
    nz = backend.ops.numpy.not_equal(volatility, 0.0)
    safe_v = backend.ops.numpy.where(nz, volatility, backend.ops.numpy.ones_like(volatility))
    val = backend.ops.numpy.divide(excess_return, safe_v)
    return backend.ops.numpy.where(nz, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='modigliani_m2_return', module='numpy', signature='port_return, port_vol', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Modigliani risk-adjusted return `0.04 + (port_return - 0.04) * (0.15 / port_vol)` with `rf = 0.04`, `sigma_m = 0.15`, returning `0.04` at `port_vol == 0`.\n\nArguments:\n    port_return: Portfolio return (>= 0).\n    port_vol: Portfolio volatility (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, 0.04 + (x - 0.04) * (0.15 / np.where(y > 0.0, y, 1.0)), 0.04)',
        spec='- Dtype: `dtypes.result_type(port_return, port_vol)` promoted to float.\n- Singular at `port_vol == 0`: uses double-`where` guard returning 0.04.',
        code='''def _modigliani_m2_return(port_return, port_vol):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "modigliani_m2_return"):
        return backend.ops.numpy.modigliani_m2_return(port_return, port_vol)
    port_return = backend.ops.convert_to_tensor(port_return)
    port_vol = backend.ops.convert_to_tensor(port_vol)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(port_return.dtype, port_vol.dtype))
    port_return = backend.ops.cast(port_return, dtype)
    port_vol = backend.ops.cast(port_vol, dtype)
    pos = backend.ops.numpy.greater(port_vol, 0.0)
    safe_v = backend.ops.numpy.where(pos, port_vol, backend.ops.numpy.ones_like(port_vol))
    val = backend.ops.numpy.add(0.04, backend.ops.numpy.multiply(backend.ops.numpy.subtract(port_return, 0.04), backend.ops.numpy.divide(0.15, safe_v)))
    rf = backend.ops.numpy.full_like(val, 0.04)
    return backend.ops.numpy.where(pos, val, rf)''',
    ),
    dict(
        name='kelly_binary_fraction', module='numpy', signature='win_prob, odds_b', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Kelly optimal bet fraction `(odds_b * win_prob - (1 - win_prob)) / odds_b` for `odds_b > 0`, returning `0.0` at `odds_b == 0`.\n\nArguments:\n    win_prob: Win probability in [0, 1].\n    odds_b: Net fractional odds (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, (y * x - (1.0 - x)) / np.where(y > 0.0, y, 1.0), 0.0)',
        spec='- Dtype: `dtypes.result_type(win_prob, odds_b)` promoted to float.\n- Singular at `odds_b == 0`: uses double-`where` guard returning 0.',
        code='''def _kelly_binary_fraction(win_prob, odds_b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kelly_binary_fraction"):
        return backend.ops.numpy.kelly_binary_fraction(win_prob, odds_b)
    win_prob = backend.ops.convert_to_tensor(win_prob)
    odds_b = backend.ops.convert_to_tensor(odds_b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(win_prob.dtype, odds_b.dtype))
    win_prob = backend.ops.cast(win_prob, dtype)
    odds_b = backend.ops.cast(odds_b, dtype)
    pos = backend.ops.numpy.greater(odds_b, 0.0)
    safe_b = backend.ops.numpy.where(pos, odds_b, backend.ops.numpy.ones_like(odds_b))
    num = backend.ops.numpy.subtract(backend.ops.numpy.multiply(safe_b, win_prob), backend.ops.numpy.subtract(1.0, win_prob))
    val = backend.ops.numpy.divide(num, safe_b)
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='rule_of_72_years', module='numpy', signature='annual_pct', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Approximate doubling time `72 / annual_pct` in years.\n\nArguments:\n    annual_pct: Annual percentage return (> 0).\n\nReturns:\n    Output tensor.',
        ref='72.0 / x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `annual_pct`.\n- Elementwise.',
        code='''def _rule_of_72_years(annual_pct):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rule_of_72_years"):
        return backend.ops.numpy.rule_of_72_years(annual_pct)
    annual_pct = backend.ops.convert_to_tensor(annual_pct)
    dtype = dtypes.promote_to_float_dtype(annual_pct.dtype)
    annual_pct = backend.ops.cast(annual_pct, dtype)
    return backend.ops.numpy.divide(72.0, annual_pct)''',
    ),
    dict(
        name='exact_doubling_years', module='numpy', signature='annual_rate', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Exact continuous/compound doubling time `ln(2) / ln(1 + annual_rate)` in years.\n\nArguments:\n    annual_rate: Annual decimal rate (> 0).\n\nReturns:\n    Output tensor.',
        ref='0.6931471805599453 / np.log1p(x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `annual_rate`.\n- Accuracy: uses `log1p(annual_rate)`.',
        code='''def _exact_doubling_years(annual_rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exact_doubling_years"):
        return backend.ops.numpy.exact_doubling_years(annual_rate)
    annual_rate = backend.ops.convert_to_tensor(annual_rate)
    dtype = dtypes.promote_to_float_dtype(annual_rate.dtype)
    annual_rate = backend.ops.cast(annual_rate, dtype)
    return backend.ops.numpy.divide(0.6931471805599453, backend.ops.numpy.log1p(annual_rate))''',
    ),
    dict(
        name='gordon_growth_price', module='numpy', signature='dividend_next, cost_of_equity', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Gordon growth stock valuation `dividend_next / (cost_of_equity - g)` with constant growth `g = 0.03`, returning `0.0` where `cost_of_equity <= 0.03`.\n\nArguments:\n    dividend_next: Expected next dividend (> 0).\n    cost_of_equity: Required return (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.03, x / np.where(y > 0.03, y - 0.03, 1.0), 0.0)',
        spec='- Dtype: `dtypes.result_type(dividend_next, cost_of_equity)` promoted to float.\n- Singular at `cost_of_equity == 0.03`: uses double-`where` guard.',
        code='''def _gordon_growth_price(dividend_next, cost_of_equity):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gordon_growth_price"):
        return backend.ops.numpy.gordon_growth_price(dividend_next, cost_of_equity)
    dividend_next = backend.ops.convert_to_tensor(dividend_next)
    cost_of_equity = backend.ops.convert_to_tensor(cost_of_equity)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(dividend_next.dtype, cost_of_equity.dtype))
    dividend_next = backend.ops.cast(dividend_next, dtype)
    cost_of_equity = backend.ops.cast(cost_of_equity, dtype)
    spread = backend.ops.numpy.subtract(cost_of_equity, 0.03)
    valid = backend.ops.numpy.greater(spread, 0.0)
    safe_s = backend.ops.numpy.where(valid, spread, backend.ops.numpy.ones_like(spread))
    val = backend.ops.numpy.divide(dividend_next, safe_s)
    return backend.ops.numpy.where(valid, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='modified_bond_duration', module='numpy', signature='macaulay_dur, ytm', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Semi-annual modified duration `macaulay_dur / (1 + ytm / 2)`.\n\nArguments:\n    macaulay_dur: Macaulay duration in years (>= 0).\n    ytm: Annual yield to maturity (>= 0).\n\nReturns:\n    Output tensor.',
        ref='x / (1.0 + 0.5 * y)',
        spec='- Dtype: `dtypes.result_type(macaulay_dur, ytm)` promoted to float.\n- Elementwise.',
        code='''def _modified_bond_duration(macaulay_dur, ytm):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "modified_bond_duration"):
        return backend.ops.numpy.modified_bond_duration(macaulay_dur, ytm)
    macaulay_dur = backend.ops.convert_to_tensor(macaulay_dur)
    ytm = backend.ops.convert_to_tensor(ytm)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(macaulay_dur.dtype, ytm.dtype))
    macaulay_dur = backend.ops.cast(macaulay_dur, dtype)
    ytm = backend.ops.cast(ytm, dtype)
    return backend.ops.numpy.divide(macaulay_dur, backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.5, ytm)))''',
    ),
    dict(
        name='zero_coupon_bond_price', module='numpy', signature='ytm, years', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Price of a $1000 face-value zero-coupon bond: `1000 * exp(-ytm * years)`.\n\nArguments:\n    ytm: Continuously compounded yield (>= 0).\n    years: Time to maturity in years (>= 0).\n\nReturns:\n    Output tensor.',
        ref='1000.0 * np.exp(-x * y)',
        spec='- Dtype: `dtypes.result_type(ytm, years)` promoted to float.\n- Elementwise.',
        code='''def _zero_coupon_bond_price(ytm, years):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "zero_coupon_bond_price"):
        return backend.ops.numpy.zero_coupon_bond_price(ytm, years)
    ytm = backend.ops.convert_to_tensor(ytm)
    years = backend.ops.convert_to_tensor(years)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(ytm.dtype, years.dtype))
    ytm = backend.ops.cast(ytm, dtype)
    years = backend.ops.cast(years, dtype)
    return backend.ops.numpy.multiply(1000.0, backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.multiply(ytm, years))))''',
    ),
    dict(
        name='mortgage_monthly_payment', module='numpy', signature='principal, annual_rate', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='30-year (360-month) fixed mortgage payment `P * r / (1 - (1 + r)^-360)` with `r = annual_rate / 12`, returning `P / 360` at `annual_rate == 0`.\n\nArguments:\n    principal: Loan principal (>= 0).\n    annual_rate: Nominal annual interest rate (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, x * (y / 12.0) / (-np.expm1(-360.0 * np.log1p(np.where(y > 0.0, y / 12.0, 1.0)))), x / 360.0)',
        spec='- Dtype: `dtypes.result_type(principal, annual_rate)` promoted to float.\n- Singular at `annual_rate == 0`: uses double-`where` guard returning `principal / 360`.',
        code='''def _mortgage_monthly_payment(principal, annual_rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mortgage_monthly_payment"):
        return backend.ops.numpy.mortgage_monthly_payment(principal, annual_rate)
    principal = backend.ops.convert_to_tensor(principal)
    annual_rate = backend.ops.convert_to_tensor(annual_rate)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(principal.dtype, annual_rate.dtype))
    principal = backend.ops.cast(principal, dtype)
    annual_rate = backend.ops.cast(annual_rate, dtype)
    pos = backend.ops.numpy.greater(annual_rate, 0.0)
    r = backend.ops.numpy.divide(annual_rate, 12.0)
    safe_r = backend.ops.numpy.where(pos, r, backend.ops.numpy.ones_like(r))
    denom = backend.ops.numpy.negative(backend.ops.numpy.expm1(backend.ops.numpy.multiply(-360.0, backend.ops.numpy.log1p(safe_r))))
    pmt = backend.ops.numpy.divide(backend.ops.numpy.multiply(principal, safe_r), denom)
    zero_pmt = backend.ops.numpy.divide(principal, 360.0)
    return backend.ops.numpy.where(pos, pmt, zero_pmt)''',
    ),
    dict(
        name='capm_expected_return', module='numpy', signature='beta, market_return', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='CAPM expected return `rf + beta * (market_return - rf)` with risk-free rate `rf = 0.04`.\n\nArguments:\n    beta: Asset market beta.\n    market_return: Expected market return.\n\nReturns:\n    Output tensor.',
        ref='0.04 + x * (y - 0.04)',
        spec='- Dtype: `dtypes.result_type(beta, market_return)` promoted to float.\n- Elementwise.',
        code='''def _capm_expected_return(beta, market_return):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "capm_expected_return"):
        return backend.ops.numpy.capm_expected_return(beta, market_return)
    beta = backend.ops.convert_to_tensor(beta)
    market_return = backend.ops.convert_to_tensor(market_return)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(beta.dtype, market_return.dtype))
    beta = backend.ops.cast(beta, dtype)
    market_return = backend.ops.cast(market_return, dtype)
    prem = backend.ops.numpy.subtract(market_return, 0.04)
    return backend.ops.numpy.add(0.04, backend.ops.numpy.multiply(beta, prem))''',
    ),
    dict(
        name='put_call_parity_put', module='numpy', signature='call_price, spot', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='European put price from put-call parity `call_price - spot + K * exp(-r * T)` with `K = 100`, `r = 0.05`, `T = 1` (`K*exp(-r*T) = 95.1229424500714`).\n\nArguments:\n    call_price: European call price (>= 0).\n    spot: Current underlying spot price (>= 0).\n\nReturns:\n    Output tensor.',
        ref='x - y + 95.1229424500714',
        spec='- Dtype: `dtypes.result_type(call_price, spot)` promoted to float.\n- Elementwise.',
        code='''def _put_call_parity_put(call_price, spot):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "put_call_parity_put"):
        return backend.ops.numpy.put_call_parity_put(call_price, spot)
    call_price = backend.ops.convert_to_tensor(call_price)
    spot = backend.ops.convert_to_tensor(spot)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(call_price.dtype, spot.dtype))
    call_price = backend.ops.cast(call_price, dtype)
    spot = backend.ops.cast(spot, dtype)
    return backend.ops.numpy.add(backend.ops.numpy.subtract(call_price, spot), 95.1229424500714)''',
    ),
    dict(
        name='bachelier_call_price', module='numpy', signature='forward_minus_strike, sigma_sqrt_t', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Bachelier normal-model European call price `(F-K)*Phi(d) + sigma*sqrt(T)*phi(d)` with `d = (F-K)/(sigma*sqrt(T))`, returning `max(F-K, 0)` when `sigma_sqrt_t == 0`.\n\nArguments:\n    forward_minus_strike: `F - K`.\n    sigma_sqrt_t: Normal volatility times sqrt(T) (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, x * sp.special.ndtr(x / np.where(y > 0.0, y, 1.0)) + np.where(y > 0.0, y, 1.0) * 0.3989422804014327 * np.exp(-0.5 * np.square(x / np.where(y > 0.0, y, 1.0))), np.maximum(x, 0.0))',
        spec='- Gaussian CDF via `erf`: `0.5 * (1 + erf(d / sqrt(2)))`.\n- Dtype: `dtypes.result_type(forward_minus_strike, sigma_sqrt_t)` promoted to float.',
        code='''def _bachelier_call_price(forward_minus_strike, sigma_sqrt_t):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bachelier_call_price"):
        return backend.ops.numpy.bachelier_call_price(forward_minus_strike, sigma_sqrt_t)
    forward_minus_strike = backend.ops.convert_to_tensor(forward_minus_strike)
    sigma_sqrt_t = backend.ops.convert_to_tensor(sigma_sqrt_t)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(forward_minus_strike.dtype, sigma_sqrt_t.dtype))
    forward_minus_strike = backend.ops.cast(forward_minus_strike, dtype)
    sigma_sqrt_t = backend.ops.cast(sigma_sqrt_t, dtype)
    pos = backend.ops.numpy.greater(sigma_sqrt_t, 0.0)
    safe_s = backend.ops.numpy.where(pos, sigma_sqrt_t, backend.ops.numpy.ones_like(sigma_sqrt_t))
    d = backend.ops.numpy.divide(forward_minus_strike, safe_s)
    cdf = backend.ops.numpy.multiply(0.5, backend.ops.numpy.add(1.0, backend.ops.math.erf(backend.ops.numpy.multiply(d, 0.7071067811865475))))
    pdf = backend.ops.numpy.multiply(0.3989422804014327, backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.5, backend.ops.numpy.square(d))))
    price = backend.ops.numpy.add(backend.ops.numpy.multiply(forward_minus_strike, cdf), backend.ops.numpy.multiply(safe_s, pdf))
    intrinsic = backend.ops.numpy.maximum(forward_minus_strike, backend.ops.numpy.zeros_like(forward_minus_strike))
    return backend.ops.numpy.where(pos, price, intrinsic)''',
    ),
    dict(
        name='calmar_ratio', module='numpy', signature='cagr, max_drawdown', arity=2, domain='positive_first',
        differentiable=True, float_output=True,
        docstring='Calmar ratio `cagr / abs(max_drawdown)`, returning `0.0` when `max_drawdown == 0`.\n\nArguments:\n    cagr: Compound annual growth rate.\n    max_drawdown: Maximum drawdown magnitude.\n\nReturns:\n    Output tensor.',
        ref='np.where(y != 0.0, x / np.abs(np.where(y != 0.0, y, 1.0)), 0.0)',
        spec='- Dtype: `dtypes.result_type(cagr, max_drawdown)` promoted to float.\n- Singular at `max_drawdown == 0`: uses double-`where` guard returning 0.',
        code='''def _calmar_ratio(cagr, max_drawdown):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "calmar_ratio"):
        return backend.ops.numpy.calmar_ratio(cagr, max_drawdown)
    cagr = backend.ops.convert_to_tensor(cagr)
    max_drawdown = backend.ops.convert_to_tensor(max_drawdown)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(cagr.dtype, max_drawdown.dtype))
    cagr = backend.ops.cast(cagr, dtype)
    max_drawdown = backend.ops.cast(max_drawdown, dtype)
    mag = backend.ops.numpy.abs(max_drawdown)
    nz = backend.ops.numpy.greater(mag, 0.0)
    safe_m = backend.ops.numpy.where(nz, mag, backend.ops.numpy.ones_like(mag))
    val = backend.ops.numpy.divide(cagr, safe_m)
    return backend.ops.numpy.where(nz, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='omega_threshold_ratio', module='numpy', signature='mean_gain, mean_loss', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Omega gain-to-loss ratio `mean_gain / mean_loss` for `mean_loss > 0`, returning `0.0` when `mean_loss == 0`.\n\nArguments:\n    mean_gain: Expected upside above threshold (>= 0).\n    mean_loss: Expected downside below threshold (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, x / np.where(y > 0.0, y, 1.0), 0.0)',
        spec='- Dtype: `dtypes.result_type(mean_gain, mean_loss)` promoted to float.\n- Singular at `mean_loss == 0`: uses double-`where` guard returning 0.',
        code='''def _omega_threshold_ratio(mean_gain, mean_loss):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "omega_threshold_ratio"):
        return backend.ops.numpy.omega_threshold_ratio(mean_gain, mean_loss)
    mean_gain = backend.ops.convert_to_tensor(mean_gain)
    mean_loss = backend.ops.convert_to_tensor(mean_loss)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(mean_gain.dtype, mean_loss.dtype))
    mean_gain = backend.ops.cast(mean_gain, dtype)
    mean_loss = backend.ops.cast(mean_loss, dtype)
    pos = backend.ops.numpy.greater(mean_loss, 0.0)
    safe_l = backend.ops.numpy.where(pos, mean_loss, backend.ops.numpy.ones_like(mean_loss))
    val = backend.ops.numpy.divide(mean_gain, safe_l)
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='herfindahl_two_asset', module='numpy', signature='w1', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Herfindahl-Hirschman concentration index for a two-asset portfolio `w1^2 + (1 - w1)^2`.\n\nArguments:\n    w1: Weight of asset 1 in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='np.square(x) + np.square(1.0 - x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `w1`.\n- Elementwise.',
        code='''def _herfindahl_two_asset(w1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "herfindahl_two_asset"):
        return backend.ops.numpy.herfindahl_two_asset(w1)
    w1 = backend.ops.convert_to_tensor(w1)
    dtype = dtypes.promote_to_float_dtype(w1.dtype)
    w1 = backend.ops.cast(w1, dtype)
    w2 = backend.ops.numpy.subtract(1.0, w1)
    return backend.ops.numpy.add(backend.ops.numpy.square(w1), backend.ops.numpy.square(w2))''',
    ),
    dict(
        name='effective_n_bets', module='numpy', signature='w1', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Effective number of bets `1 / (w1^2 + (1 - w1)^2)` in a two-asset portfolio.\n\nArguments:\n    w1: Weight of asset 1 in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='1.0 / (np.square(x) + np.square(1.0 - x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `w1`.\n- Denominator >= 0.5 everywhere on [0, 1].',
        code='''def _effective_n_bets(w1):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "effective_n_bets"):
        return backend.ops.numpy.effective_n_bets(w1)
    w1 = backend.ops.convert_to_tensor(w1)
    dtype = dtypes.promote_to_float_dtype(w1.dtype)
    w1 = backend.ops.cast(w1, dtype)
    hhi = backend.ops.numpy.add(backend.ops.numpy.square(w1), backend.ops.numpy.square(backend.ops.numpy.subtract(1.0, w1)))
    return backend.ops.numpy.divide(1.0, hhi)''',
    ),
    dict(
        name='dividend_yield_pct', module='numpy', signature='annual_dividend, share_price', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Trailing dividend yield in percent `100 * annual_dividend / share_price`.\n\nArguments:\n    annual_dividend: Annual dividend per share (> 0).\n    share_price: Current share price (> 0).\n\nReturns:\n    Output tensor.',
        ref='100.0 * x / y',
        spec='- Dtype: `dtypes.result_type(annual_dividend, share_price)` promoted to float.\n- Elementwise.',
        code='''def _dividend_yield_pct(annual_dividend, share_price):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "dividend_yield_pct"):
        return backend.ops.numpy.dividend_yield_pct(annual_dividend, share_price)
    annual_dividend = backend.ops.convert_to_tensor(annual_dividend)
    share_price = backend.ops.convert_to_tensor(share_price)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(annual_dividend.dtype, share_price.dtype))
    annual_dividend = backend.ops.cast(annual_dividend, dtype)
    share_price = backend.ops.cast(share_price, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(100.0, annual_dividend), share_price)''',
    ),
    dict(
        name='loan_to_value_ratio', module='numpy', signature='loan_amount, asset_value', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Loan-to-value ratio `loan_amount / asset_value`.\n\nArguments:\n    loan_amount: Debt balance (> 0).\n    asset_value: Collateral market value (> 0).\n\nReturns:\n    Output tensor.',
        ref='x / y',
        spec='- Dtype: `dtypes.result_type(loan_amount, asset_value)` promoted to float.\n- Elementwise.',
        code='''def _loan_to_value_ratio(loan_amount, asset_value):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "loan_to_value_ratio"):
        return backend.ops.numpy.loan_to_value_ratio(loan_amount, asset_value)
    loan_amount = backend.ops.convert_to_tensor(loan_amount)
    asset_value = backend.ops.convert_to_tensor(asset_value)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(loan_amount.dtype, asset_value.dtype))
    loan_amount = backend.ops.cast(loan_amount, dtype)
    asset_value = backend.ops.cast(asset_value, dtype)
    return backend.ops.numpy.divide(loan_amount, asset_value)''',
    ),

    # --- STATISTICS (18) ---
    dict(
        name='rayleigh_pdf', module='numpy', signature='x, scale', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Rayleigh probability density `(x / scale^2) * exp(-0.5 * (x / scale)^2)`.\n\nArguments:\n    x: Non-negative support (> 0).\n    scale: Scale parameter (> 0).\n\nReturns:\n    Output tensor.',
        ref='(x / np.square(y)) * np.exp(-0.5 * np.square(x / y))',
        spec='- Dtype: `dtypes.result_type(x, scale)` promoted to float.\n- Elementwise.',
        code='''def _rayleigh_pdf(x, scale):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "rayleigh_pdf"):
        return backend.ops.numpy.rayleigh_pdf(x, scale)
    x = backend.ops.convert_to_tensor(x)
    scale = backend.ops.convert_to_tensor(scale)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, scale.dtype))
    x = backend.ops.cast(x, dtype)
    scale = backend.ops.cast(scale, dtype)
    z = backend.ops.numpy.divide(x, scale)
    return backend.ops.numpy.multiply(backend.ops.numpy.divide(z, scale), backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.5, backend.ops.numpy.square(z))))''',
    ),
    dict(
        name='cauchy_std_pdf', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Standard Cauchy probability density `1 / (pi * (1 + x^2))`.\n\nArguments:\n    x: Real input tensor.\n\nReturns:\n    Output tensor.',
        ref='0.3183098861837907 / (1.0 + np.square(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Constant `1 / pi = 0.3183098861837907`.',
        code='''def _cauchy_std_pdf(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cauchy_std_pdf"):
        return backend.ops.numpy.cauchy_std_pdf(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.divide(0.3183098861837907, backend.ops.numpy.add(1.0, backend.ops.numpy.square(x)))''',
    ),
    dict(
        name='cauchy_std_cdf', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Standard Cauchy cumulative distribution `0.5 + arctan(x) / pi`.\n\nArguments:\n    x: Real input tensor.\n\nReturns:\n    Output tensor.',
        ref='0.5 + 0.3183098861837907 * np.arctan(x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Elementwise.',
        code='''def _cauchy_std_cdf(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cauchy_std_cdf"):
        return backend.ops.numpy.cauchy_std_cdf(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.add(0.5, backend.ops.numpy.multiply(0.3183098861837907, backend.ops.numpy.arctan(x)))''',
    ),
    dict(
        name='gumbel_std_cdf', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Standard Gumbel cumulative distribution `exp(-exp(-x))`.\n\nArguments:\n    x: Real input tensor.\n\nReturns:\n    Output tensor.',
        ref='np.exp(-np.exp(-x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Elementwise.',
        code='''def _gumbel_std_cdf(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gumbel_std_cdf"):
        return backend.ops.numpy.gumbel_std_cdf(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.exp(backend.ops.numpy.negative(x))))''',
    ),
    dict(
        name='gumbel_std_pdf', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Standard Gumbel probability density `exp(-(x + exp(-x)))`.\n\nArguments:\n    x: Real input tensor.\n\nReturns:\n    Output tensor.',
        ref='np.exp(-(x + np.exp(-x)))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Elementwise.',
        code='''def _gumbel_std_pdf(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gumbel_std_pdf"):
        return backend.ops.numpy.gumbel_std_pdf(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.negative(backend.ops.numpy.add(x, backend.ops.numpy.exp(backend.ops.numpy.negative(x)))))''',
    ),
    dict(
        name='pareto_survival', module='numpy', signature='x, alpha', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Pareto Type-I survival function `(1 / x)^alpha` for scale `xm = 1` and `x >= 1`.\n\nArguments:\n    x: Input values (>= 1).\n    alpha: Tail shape parameter (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.power(1.0 / x, y)',
        spec='- Dtype: `dtypes.result_type(x, alpha)` promoted to float.\n- Elementwise.',
        code='''def _pareto_survival(x, alpha):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "pareto_survival"):
        return backend.ops.numpy.pareto_survival(x, alpha)
    x = backend.ops.convert_to_tensor(x)
    alpha = backend.ops.convert_to_tensor(alpha)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, alpha.dtype))
    x = backend.ops.cast(x, dtype)
    alpha = backend.ops.cast(alpha, dtype)
    return backend.ops.numpy.power(backend.ops.numpy.divide(1.0, x), alpha)''',
    ),
    dict(
        name='lomax_cdf', module='numpy', signature='x, alpha', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Lomax (Pareto Type-II) CDF with unit scale: `1 - (1 + x)^(-alpha)`.\n\nArguments:\n    x: Non-negative support (>= 0).\n    alpha: Shape parameter (>= 0).\n\nReturns:\n    Output tensor.',
        ref='1.0 - np.power(1.0 + x, -y)',
        spec='- Dtype: `dtypes.result_type(x, alpha)` promoted to float.\n- Elementwise.',
        code='''def _lomax_cdf(x, alpha):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lomax_cdf"):
        return backend.ops.numpy.lomax_cdf(x, alpha)
    x = backend.ops.convert_to_tensor(x)
    alpha = backend.ops.convert_to_tensor(alpha)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, alpha.dtype))
    x = backend.ops.cast(x, dtype)
    alpha = backend.ops.cast(alpha, dtype)
    return backend.ops.numpy.subtract(1.0, backend.ops.numpy.power(backend.ops.numpy.add(1.0, x), backend.ops.numpy.negative(alpha)))''',
    ),
    dict(
        name='kumaraswamy_cdf', module='numpy', signature='x, a', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Kumaraswamy CDF `1 - (1 - x^a)^2` with second shape parameter `b = 2`.\n\nArguments:\n    x: Input in [0, 1).\n    a: First shape parameter in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, 1.0 - np.square(1.0 - np.power(np.where(x > 0.0, x, 1.0), y)), 0.0)',
        spec='- Dtype: `dtypes.result_type(x, a)` promoted to float.\n- Singular at `x == 0` when `a < 1`: uses double-`where` guard returning 0.',
        code='''def _kumaraswamy_cdf(x, a):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kumaraswamy_cdf"):
        return backend.ops.numpy.kumaraswamy_cdf(x, a)
    x = backend.ops.convert_to_tensor(x)
    a = backend.ops.convert_to_tensor(a)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(x.dtype, a.dtype))
    x = backend.ops.cast(x, dtype)
    a = backend.ops.cast(a, dtype)
    pos = backend.ops.numpy.greater(x, 0.0)
    safe_x = backend.ops.numpy.where(pos, x, backend.ops.numpy.ones_like(x))
    term = backend.ops.numpy.subtract(1.0, backend.ops.numpy.power(safe_x, a))
    val = backend.ops.numpy.subtract(1.0, backend.ops.numpy.square(term))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='exponential_entropy', module='numpy', signature='rate', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Differential entropy of an exponential distribution `1 - ln(rate)` in nats.\n\nArguments:\n    rate: Exponential rate parameter (> 0).\n\nReturns:\n    Output tensor.',
        ref='1.0 - np.log(x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `rate`.\n- Elementwise.',
        code='''def _exponential_entropy(rate):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "exponential_entropy"):
        return backend.ops.numpy.exponential_entropy(rate)
    rate = backend.ops.convert_to_tensor(rate)
    dtype = dtypes.promote_to_float_dtype(rate.dtype)
    rate = backend.ops.cast(rate, dtype)
    return backend.ops.numpy.subtract(1.0, backend.ops.numpy.log(rate))''',
    ),
    dict(
        name='bernoulli_binary_entropy', module='numpy', signature='p', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Binary Shannon entropy in nats: `-p*ln(p) - (1-p)*ln(1-p)`, returning `0.0` at `p == 0`.\n\nArguments:\n    p: Probability in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, -(x * np.log(np.where(x > 0.0, x, 1.0)) + (1.0 - x) * np.log1p(-x)), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `p`.\n- Singular at `p == 0`: uses double-`where` guard returning 0.',
        code='''def _bernoulli_binary_entropy(p):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bernoulli_binary_entropy"):
        return backend.ops.numpy.bernoulli_binary_entropy(p)
    p = backend.ops.convert_to_tensor(p)
    dtype = dtypes.promote_to_float_dtype(p.dtype)
    p = backend.ops.cast(p, dtype)
    pos = backend.ops.numpy.greater(p, 0.0)
    safe_p = backend.ops.numpy.where(pos, p, backend.ops.numpy.ones_like(p))
    h = backend.ops.numpy.negative(backend.ops.numpy.add(backend.ops.numpy.multiply(safe_p, backend.ops.numpy.log(safe_p)), backend.ops.numpy.multiply(backend.ops.numpy.subtract(1.0, safe_p), backend.ops.numpy.log1p(backend.ops.numpy.negative(safe_p)))))
    return backend.ops.numpy.where(pos, h, backend.ops.numpy.zeros_like(h))''',
    ),
    dict(
        name='sorensen_dice_continuous', module='numpy', signature='a, b', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Elementwise continuous Dice coefficient `2 * a * b / (a^2 + b^2)`, returning `1.0` when `a == 0` and `b == 0`.\n\nArguments:\n    a: First non-negative tensor (>= 0).\n    b: Second non-negative tensor (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where((np.square(x) + np.square(y)) > 0.0, 2.0 * x * y / np.where((np.square(x) + np.square(y)) > 0.0, np.square(x) + np.square(y), 1.0), 1.0)',
        spec='- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `(0, 0)`: uses double-`where` guard returning 1.0.',
        code='''def _sorensen_dice_continuous(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "sorensen_dice_continuous"):
        return backend.ops.numpy.sorensen_dice_continuous(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    den = backend.ops.numpy.add(backend.ops.numpy.square(a), backend.ops.numpy.square(b))
    pos = backend.ops.numpy.greater(den, 0.0)
    safe_d = backend.ops.numpy.where(pos, den, backend.ops.numpy.ones_like(den))
    val = backend.ops.numpy.divide(backend.ops.numpy.multiply(2.0, backend.ops.numpy.multiply(a, b)), safe_d)
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.ones_like(val))''',
    ),
    dict(
        name='jaccard_index_continuous', module='numpy', signature='a, b', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Elementwise weighted Jaccard similarity `min(a, b) / max(a, b)`, returning `1.0` where `max(a, b) == 0`.\n\nArguments:\n    a: First non-negative tensor (>= 0).\n    b: Second non-negative tensor (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(np.maximum(x, y) > 0.0, np.minimum(x, y) / np.where(np.maximum(x, y) > 0.0, np.maximum(x, y), 1.0), 1.0)',
        spec='- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular when both inputs are 0: uses double-`where` guard returning 1.0.',
        code='''def _jaccard_index_continuous(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "jaccard_index_continuous"):
        return backend.ops.numpy.jaccard_index_continuous(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    hi = backend.ops.numpy.maximum(a, b)
    lo = backend.ops.numpy.minimum(a, b)
    pos = backend.ops.numpy.greater(hi, 0.0)
    safe_hi = backend.ops.numpy.where(pos, hi, backend.ops.numpy.ones_like(hi))
    val = backend.ops.numpy.divide(lo, safe_hi)
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.ones_like(val))''',
    ),
    dict(
        name='bray_curtis_dissimilarity', module='numpy', signature='u, v', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Bray-Curtis dissimilarity `sum(|u - v|) / sum(u + v)` along the last axis, returning `0.0` when `sum(u + v) == 0`.\n\nArguments:\n    u: First non-negative composition tensor.\n    v: Second non-negative composition tensor.\n\nReturns:\n    Output tensor.',
        ref='np.where(np.sum(x + y, axis=-1) > 0.0, np.sum(np.abs(x - y), axis=-1) / np.where(np.sum(x + y, axis=-1) > 0.0, np.sum(x + y, axis=-1), 1.0), 0.0)',
        spec='- Dtype: `dtypes.result_type(u, v)` promoted to float.\n- Reduces along `axis=-1`; singular when total is 0, guarded with double-`where`.',
        code='''def _bray_curtis_dissimilarity(u, v):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bray_curtis_dissimilarity"):
        return backend.ops.numpy.bray_curtis_dissimilarity(u, v)
    u = backend.ops.convert_to_tensor(u)
    v = backend.ops.convert_to_tensor(v)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(u.dtype, v.dtype))
    u = backend.ops.cast(u, dtype)
    v = backend.ops.cast(v, dtype)
    num = backend.ops.numpy.sum(backend.ops.numpy.abs(backend.ops.numpy.subtract(u, v)), axis=-1)
    den = backend.ops.numpy.sum(backend.ops.numpy.add(u, v), axis=-1)
    pos = backend.ops.numpy.greater(den, 0.0)
    safe_den = backend.ops.numpy.where(pos, den, backend.ops.numpy.ones_like(den))
    val = backend.ops.numpy.divide(num, safe_den)
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='hellinger_distance_prob', module='numpy', signature='p, q', arity=2, domain='unit',
        differentiable=True, float_output=True,
        docstring='Hellinger distance `(1 / sqrt(2)) * sqrt(sum((sqrt(p) - sqrt(q))^2, axis=-1))` for probability vectors, guarding `p, q == 0`.\n\nArguments:\n    p: First probability tensor in [0, 1).\n    q: Second probability tensor in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='0.7071067811865475 * np.sqrt(np.where(np.sum(np.square(np.sqrt(x) - np.sqrt(y)), axis=-1) > 0.0, np.sum(np.square(np.sqrt(x) - np.sqrt(y)), axis=-1), 0.0))',
        spec='- Dtype: `dtypes.result_type(p, q)` promoted to float.\n- Singularities at `p == 0`, `q == 0`, and `p == q` guarded with double-`where`.',
        code='''def _hellinger_distance_prob(p, q):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hellinger_distance_prob"):
        return backend.ops.numpy.hellinger_distance_prob(p, q)
    p = backend.ops.convert_to_tensor(p)
    q = backend.ops.convert_to_tensor(q)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(p.dtype, q.dtype))
    p = backend.ops.cast(p, dtype)
    q = backend.ops.cast(q, dtype)
    p_pos = backend.ops.numpy.greater(p, 0.0)
    q_pos = backend.ops.numpy.greater(q, 0.0)
    sp = backend.ops.numpy.where(p_pos, backend.ops.numpy.sqrt(backend.ops.numpy.where(p_pos, p, backend.ops.numpy.ones_like(p))), backend.ops.numpy.zeros_like(p))
    sq = backend.ops.numpy.where(q_pos, backend.ops.numpy.sqrt(backend.ops.numpy.where(q_pos, q, backend.ops.numpy.ones_like(q))), backend.ops.numpy.zeros_like(q))
    ss = backend.ops.numpy.sum(backend.ops.numpy.square(backend.ops.numpy.subtract(sp, sq)), axis=-1)
    s_pos = backend.ops.numpy.greater(ss, 0.0)
    safe_ss = backend.ops.numpy.where(s_pos, ss, backend.ops.numpy.ones_like(ss))
    val = backend.ops.numpy.multiply(0.7071067811865475, backend.ops.numpy.sqrt(safe_ss))
    return backend.ops.numpy.where(s_pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='poisson_deviance_element', module='numpy', signature='y_true, y_pred', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Unit Poisson deviance `2 * (y_true * ln(y_true / y_pred) - (y_true - y_pred))`.\n\nArguments:\n    y_true: Observed count (> 0).\n    y_pred: Predicted rate (> 0).\n\nReturns:\n    Output tensor.',
        ref='2.0 * (x * np.log(x / y) - (x - y))',
        spec='- Dtype: `dtypes.result_type(y_true, y_pred)` promoted to float.\n- Elementwise.',
        code='''def _poisson_deviance_element(y_true, y_pred):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "poisson_deviance_element"):
        return backend.ops.numpy.poisson_deviance_element(y_true, y_pred)
    y_true = backend.ops.convert_to_tensor(y_true)
    y_pred = backend.ops.convert_to_tensor(y_pred)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(y_true.dtype, y_pred.dtype))
    y_true = backend.ops.cast(y_true, dtype)
    y_pred = backend.ops.cast(y_pred, dtype)
    term = backend.ops.numpy.multiply(y_true, backend.ops.numpy.log(backend.ops.numpy.divide(y_true, y_pred)))
    return backend.ops.numpy.multiply(2.0, backend.ops.numpy.subtract(term, backend.ops.numpy.subtract(y_true, y_pred)))''',
    ),
    dict(
        name='skewness_excess_1d', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Sample Fisher-Pearson skewness `mean(((x - mu) / sigma)^3)` along the last axis, returning `0.0` where `sigma == 0`.\n\nArguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.',
        ref='np.where(np.std(x, axis=-1) > 0.0, np.mean(np.power((x - np.mean(x, axis=-1, keepdims=True)) / np.where(np.std(x, axis=-1, keepdims=True) > 0.0, np.std(x, axis=-1, keepdims=True), 1.0), 3.0), axis=-1), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Reduces along `axis=-1`; singular when `std == 0`, guarded with double-`where`.',
        code='''def _skewness_excess_1d(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "skewness_excess_1d"):
        return backend.ops.numpy.skewness_excess_1d(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=-1, keepdims=True)
    diff = backend.ops.numpy.subtract(x, mu)
    var = backend.ops.numpy.mean(backend.ops.numpy.square(diff), axis=-1, keepdims=True)
    pos = backend.ops.numpy.greater(var, 0.0)
    safe_var = backend.ops.numpy.where(pos, var, backend.ops.numpy.ones_like(var))
    sd = backend.ops.numpy.sqrt(safe_var)
    z = backend.ops.numpy.divide(diff, sd)
    skew = backend.ops.numpy.mean(backend.ops.numpy.multiply(z, backend.ops.numpy.square(z)), axis=-1, keepdims=True)
    res = backend.ops.numpy.where(pos, skew, backend.ops.numpy.zeros_like(skew))
    return backend.ops.numpy.squeeze(res, axis=-1)''',
    ),
    dict(
        name='kurtosis_excess_1d', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Sample excess kurtosis `mean(((x - mu) / sigma)^4) - 3` along the last axis, returning `0.0` where `sigma == 0`.\n\nArguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.',
        ref='np.where(np.std(x, axis=-1) > 0.0, np.mean(np.power((x - np.mean(x, axis=-1, keepdims=True)) / np.where(np.std(x, axis=-1, keepdims=True) > 0.0, np.std(x, axis=-1, keepdims=True), 1.0), 4.0), axis=-1) - 3.0, 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Reduces along `axis=-1`; singular when `std == 0`, guarded with double-`where`.',
        code='''def _kurtosis_excess_1d(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "kurtosis_excess_1d"):
        return backend.ops.numpy.kurtosis_excess_1d(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mu = backend.ops.numpy.mean(x, axis=-1, keepdims=True)
    diff = backend.ops.numpy.subtract(x, mu)
    var = backend.ops.numpy.mean(backend.ops.numpy.square(diff), axis=-1, keepdims=True)
    pos = backend.ops.numpy.greater(var, 0.0)
    safe_var = backend.ops.numpy.where(pos, var, backend.ops.numpy.ones_like(var))
    z2 = backend.ops.numpy.divide(backend.ops.numpy.square(diff), safe_var)
    kurt = backend.ops.numpy.subtract(backend.ops.numpy.mean(backend.ops.numpy.square(z2), axis=-1, keepdims=True), 3.0)
    res = backend.ops.numpy.where(pos, kurt, backend.ops.numpy.zeros_like(kurt))
    return backend.ops.numpy.squeeze(res, axis=-1)''',
    ),
    dict(
        name='chi_square_1dof_pdf', module='numpy', signature='x', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Chi-square (k=1) probability density `exp(-x/2) / sqrt(2 * pi * x)`.\n\nArguments:\n    x: Positive support (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.exp(-0.5 * x) / np.sqrt(6.283185307179586 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Elementwise.',
        code='''def _chi_square_1dof_pdf(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "chi_square_1dof_pdf"):
        return backend.ops.numpy.chi_square_1dof_pdf(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    num = backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.5, x))
    den = backend.ops.numpy.sqrt(backend.ops.numpy.multiply(6.283185307179586, x))
    return backend.ops.numpy.divide(num, den)''',
    ),

    # --- SIGNAL PROCESSING (18) ---
    dict(
        name='nyquist_folding_freq', module='numpy', signature='freq_hz, sample_rate_hz', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Nyquist bandwidth `0.5 * sample_rate_hz` minus excess above Nyquist (unwrapped alias distance): `abs(freq_hz - sample_rate_hz * round(freq_hz / sample_rate_hz))` for `sample_rate_hz > 0`, returning `0.0` at `0`.\n\nArguments:\n    freq_hz: Input frequency (Hz, >= 0).\n    sample_rate_hz: Sampling rate (Hz, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, np.abs(x - y * np.round(x / np.where(y > 0.0, y, 1.0))), 0.0)',
        spec='- Dtype: `dtypes.result_type(freq_hz, sample_rate_hz)` promoted to float.\n- Singular at `sample_rate_hz == 0`: uses double-`where` guard returning 0.',
        code='''def _nyquist_folding_freq(freq_hz, sample_rate_hz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "nyquist_folding_freq"):
        return backend.ops.numpy.nyquist_folding_freq(freq_hz, sample_rate_hz)
    freq_hz = backend.ops.convert_to_tensor(freq_hz)
    sample_rate_hz = backend.ops.convert_to_tensor(sample_rate_hz)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(freq_hz.dtype, sample_rate_hz.dtype))
    freq_hz = backend.ops.cast(freq_hz, dtype)
    sample_rate_hz = backend.ops.cast(sample_rate_hz, dtype)
    pos = backend.ops.numpy.greater(sample_rate_hz, 0.0)
    safe_fs = backend.ops.numpy.where(pos, sample_rate_hz, backend.ops.numpy.ones_like(sample_rate_hz))
    folded = backend.ops.numpy.abs(backend.ops.numpy.subtract(freq_hz, backend.ops.numpy.multiply(safe_fs, backend.ops.numpy.round(backend.ops.numpy.divide(freq_hz, safe_fs)))))
    return backend.ops.numpy.where(pos, folded, backend.ops.numpy.zeros_like(folded))''',
    ),
    dict(
        name='power_ratio_to_db', module='numpy', signature='power_ratio', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Power ratio converted to decibels: `10 * log10(power_ratio)`.\n\nArguments:\n    power_ratio: Linear power ratio (> 0).\n\nReturns:\n    Output tensor.',
        ref='10.0 * np.log10(x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `power_ratio`.\n- Elementwise.',
        code='''def _power_ratio_to_db(power_ratio):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "power_ratio_to_db"):
        return backend.ops.numpy.power_ratio_to_db(power_ratio)
    power_ratio = backend.ops.convert_to_tensor(power_ratio)
    dtype = dtypes.promote_to_float_dtype(power_ratio.dtype)
    power_ratio = backend.ops.cast(power_ratio, dtype)
    return backend.ops.numpy.multiply(10.0, backend.ops.numpy.log10(power_ratio))''',
    ),
    dict(
        name='db_to_power_ratio', module='numpy', signature='db', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Decibels converted to linear power ratio: `10^(db / 10)`.\n\nArguments:\n    db: Level in decibels.\n\nReturns:\n    Output tensor.',
        ref='np.power(10.0, 0.1 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `db`.\n- Elementwise.',
        code='''def _db_to_power_ratio(db):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "db_to_power_ratio"):
        return backend.ops.numpy.db_to_power_ratio(db)
    db = backend.ops.convert_to_tensor(db)
    dtype = dtypes.promote_to_float_dtype(db.dtype)
    db = backend.ops.cast(db, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(0.23025850929940458, db))''',
    ),
    dict(
        name='snr_db_from_rms', module='numpy', signature='signal_rms, noise_rms', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Signal-to-noise ratio in decibels from RMS amplitudes: `20 * log10(signal_rms / noise_rms)`.\n\nArguments:\n    signal_rms: Signal RMS amplitude (> 0).\n    noise_rms: Noise RMS amplitude (> 0).\n\nReturns:\n    Output tensor.',
        ref='20.0 * np.log10(x / y)',
        spec='- Dtype: `dtypes.result_type(signal_rms, noise_rms)` promoted to float.\n- Elementwise.',
        code='''def _snr_db_from_rms(signal_rms, noise_rms):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "snr_db_from_rms"):
        return backend.ops.numpy.snr_db_from_rms(signal_rms, noise_rms)
    signal_rms = backend.ops.convert_to_tensor(signal_rms)
    noise_rms = backend.ops.convert_to_tensor(noise_rms)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(signal_rms.dtype, noise_rms.dtype))
    signal_rms = backend.ops.cast(signal_rms, dtype)
    noise_rms = backend.ops.cast(noise_rms, dtype)
    return backend.ops.numpy.multiply(20.0, backend.ops.numpy.log10(backend.ops.numpy.divide(signal_rms, noise_rms)))''',
    ),
    dict(
        name='enob_from_sinad_db', module='numpy', signature='sinad_db', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Effective number of bits (ENOB) of an ADC: `(sinad_db - 1.76) / 6.02`.\n\nArguments:\n    sinad_db: Signal-to-noise-and-distortion ratio (dB).\n\nReturns:\n    Output tensor.',
        ref='(x - 1.76) / 6.02',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `sinad_db`.\n- Elementwise.',
        code='''def _enob_from_sinad_db(sinad_db):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "enob_from_sinad_db"):
        return backend.ops.numpy.enob_from_sinad_db(sinad_db)
    sinad_db = backend.ops.convert_to_tensor(sinad_db)
    dtype = dtypes.promote_to_float_dtype(sinad_db.dtype)
    sinad_db = backend.ops.cast(sinad_db, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.subtract(sinad_db, 1.76), 6.02)''',
    ),
    dict(
        name='erb_bandwidth_hz', module='numpy', signature='freq_hz', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Glasberg-Moore equivalent rectangular bandwidth in Hz: `24.7 * (4.37 * (freq_hz / 1000) + 1)`.\n\nArguments:\n    freq_hz: Center frequency (Hz, >= 0).\n\nReturns:\n    Output tensor.',
        ref='24.7 * (0.00437 * x + 1.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `freq_hz`.\n- Elementwise.',
        code='''def _erb_bandwidth_hz(freq_hz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "erb_bandwidth_hz"):
        return backend.ops.numpy.erb_bandwidth_hz(freq_hz)
    freq_hz = backend.ops.convert_to_tensor(freq_hz)
    dtype = dtypes.promote_to_float_dtype(freq_hz.dtype)
    freq_hz = backend.ops.cast(freq_hz, dtype)
    return backend.ops.numpy.multiply(24.7, backend.ops.numpy.add(backend.ops.numpy.multiply(0.00437, freq_hz), 1.0))''',
    ),
    dict(
        name='hz_to_semitones_a440', module='numpy', signature='freq_hz', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Musical pitch in semitones relative to A4 (440 Hz): `12 * log2(freq_hz / 440)`.\n\nArguments:\n    freq_hz: Frequency (Hz, > 0).\n\nReturns:\n    Output tensor.',
        ref='12.0 * np.log2(x / 440.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `freq_hz`.\n- Elementwise.',
        code='''def _hz_to_semitones_a440(freq_hz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hz_to_semitones_a440"):
        return backend.ops.numpy.hz_to_semitones_a440(freq_hz)
    freq_hz = backend.ops.convert_to_tensor(freq_hz)
    dtype = dtypes.promote_to_float_dtype(freq_hz.dtype)
    freq_hz = backend.ops.cast(freq_hz, dtype)
    return backend.ops.numpy.multiply(12.0, backend.ops.numpy.log2(backend.ops.numpy.divide(freq_hz, 440.0)))''',
    ),
    dict(
        name='semitones_to_hz_a440', module='numpy', signature='semitones', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Frequency in Hz from semitones relative to A4 (440 Hz): `440 * 2^(semitones / 12)`.\n\nArguments:\n    semitones: Semitone offset from A4.\n\nReturns:\n    Output tensor.',
        ref='440.0 * np.power(2.0, x / 12.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `semitones`.\n- Elementwise.',
        code='''def _semitones_to_hz_a440(semitones):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "semitones_to_hz_a440"):
        return backend.ops.numpy.semitones_to_hz_a440(semitones)
    semitones = backend.ops.convert_to_tensor(semitones)
    dtype = dtypes.promote_to_float_dtype(semitones.dtype)
    semitones = backend.ops.cast(semitones, dtype)
    return backend.ops.numpy.multiply(440.0, backend.ops.numpy.exp2(backend.ops.numpy.divide(semitones, 12.0)))''',
    ),
    dict(
        name='mu_law_compress', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='G.711 mu-law companding (`mu = 255`): `sign(x) * ln(1 + 255 * |x|) / ln(256)`.\n\nArguments:\n    x: Normalized audio sample.\n\nReturns:\n    Output tensor.',
        ref='np.sign(x) * np.log1p(255.0 * np.abs(x)) / 5.545177444479562',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Constant `ln(256) = 5.545177444479562`.',
        code='''def _mu_law_compress(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mu_law_compress"):
        return backend.ops.numpy.mu_law_compress(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    mag = backend.ops.numpy.log1p(backend.ops.numpy.multiply(255.0, backend.ops.numpy.abs(x)))
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.numpy.sign(x), mag), 5.545177444479562)''',
    ),
    dict(
        name='mu_law_expand', module='numpy', signature='y', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='G.711 mu-law expansion (`mu = 255`): `sign(y) * (256^|y| - 1) / 255`.\n\nArguments:\n    y: Companded sample in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='np.sign(x) * np.expm1(5.545177444479562 * np.abs(x)) / 255.0',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `y`.\n- Uses `expm1(ln(256) * |y|)` for accuracy near 0.',
        code='''def _mu_law_expand(y):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mu_law_expand"):
        return backend.ops.numpy.mu_law_expand(y)
    y = backend.ops.convert_to_tensor(y)
    dtype = dtypes.promote_to_float_dtype(y.dtype)
    y = backend.ops.cast(y, dtype)
    mag = backend.ops.numpy.expm1(backend.ops.numpy.multiply(5.545177444479562, backend.ops.numpy.abs(y)))
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(backend.ops.numpy.sign(y), mag), 255.0)''',
    ),
    dict(
        name='chebyshev_t3_poly', module='numpy', signature='x', arity=1, domain='any',
        differentiable=True, float_output=True,
        docstring='Third-degree Chebyshev polynomial of the first kind: `4 * x^3 - 3 * x`.\n\nArguments:\n    x: Input tensor.\n\nReturns:\n    Output tensor.',
        ref='4.0 * np.power(x, 3.0) - 3.0 * x',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Factored as `x * (4 * x^2 - 3)`.',
        code='''def _chebyshev_t3_poly(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "chebyshev_t3_poly"):
        return backend.ops.numpy.chebyshev_t3_poly(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    inner = backend.ops.numpy.subtract(backend.ops.numpy.multiply(4.0, backend.ops.numpy.square(x)), 3.0)
    return backend.ops.numpy.multiply(x, inner)''',
    ),
    dict(
        name='raised_cosine_taper', module='numpy', signature='u', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Raised-cosine Hann-like taper `0.5 * (1 - cos(pi * u))` for normalized position `u` in [0, 1).\n\nArguments:\n    u: Normalized position in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='0.5 * (1.0 - np.cos(3.141592653589793 * x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `u`.\n- Elementwise.',
        code='''def _raised_cosine_taper(u):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "raised_cosine_taper"):
        return backend.ops.numpy.raised_cosine_taper(u)
    u = backend.ops.convert_to_tensor(u)
    dtype = dtypes.promote_to_float_dtype(u.dtype)
    u = backend.ops.cast(u, dtype)
    return backend.ops.numpy.multiply(0.5, backend.ops.numpy.subtract(1.0, backend.ops.numpy.cos(backend.ops.numpy.multiply(3.141592653589793, u))))''',
    ),
    dict(
        name='gaussian_pulse_envelope', module='numpy', signature='t, sigma', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Gaussian RF pulse envelope `exp(-0.5 * (t / sigma)^2)`.\n\nArguments:\n    t: Time offset (> 0).\n    sigma: Pulse width (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.exp(-0.5 * np.square(x / y))',
        spec='- Dtype: `dtypes.result_type(t, sigma)` promoted to float.\n- Elementwise.',
        code='''def _gaussian_pulse_envelope(t, sigma):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "gaussian_pulse_envelope"):
        return backend.ops.numpy.gaussian_pulse_envelope(t, sigma)
    t = backend.ops.convert_to_tensor(t)
    sigma = backend.ops.convert_to_tensor(sigma)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(t.dtype, sigma.dtype))
    t = backend.ops.cast(t, dtype)
    sigma = backend.ops.cast(sigma, dtype)
    return backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.5, backend.ops.numpy.square(backend.ops.numpy.divide(t, sigma))))''',
    ),
    dict(
        name='lorentzian_spectral_line', module='numpy', signature='delta_f, hwhm', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Unit-peak Lorentzian resonance profile `1 / (1 + (delta_f / hwhm)^2)`.\n\nArguments:\n    delta_f: Frequency detuning (> 0).\n    hwhm: Half-width at half-maximum (> 0).\n\nReturns:\n    Output tensor.',
        ref='1.0 / (1.0 + np.square(x / y))',
        spec='- Dtype: `dtypes.result_type(delta_f, hwhm)` promoted to float.\n- Elementwise.',
        code='''def _lorentzian_spectral_line(delta_f, hwhm):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lorentzian_spectral_line"):
        return backend.ops.numpy.lorentzian_spectral_line(delta_f, hwhm)
    delta_f = backend.ops.convert_to_tensor(delta_f)
    hwhm = backend.ops.convert_to_tensor(hwhm)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(delta_f.dtype, hwhm.dtype))
    delta_f = backend.ops.cast(delta_f, dtype)
    hwhm = backend.ops.cast(hwhm, dtype)
    return backend.ops.numpy.divide(1.0, backend.ops.numpy.add(1.0, backend.ops.numpy.square(backend.ops.numpy.divide(delta_f, hwhm))))''',
    ),
    dict(
        name='fm_sideband_ratio', module='numpy', signature='peak_dev_hz, mod_freq_hz', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Narrowband FM carrier-to-total power proxy `1 / (1 + 0.5 * (peak_dev_hz / mod_freq_hz)^2)` for `mod_freq_hz > 0`, returning `0.0` at `mod_freq_hz == 0`.\n\nArguments:\n    peak_dev_hz: Peak frequency deviation (Hz, >= 0).\n    mod_freq_hz: Modulating frequency (Hz, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, 1.0 / (1.0 + 0.5 * np.square(x / np.where(y > 0.0, y, 1.0))), 0.0)',
        spec='- Dtype: `dtypes.result_type(peak_dev_hz, mod_freq_hz)` promoted to float.\n- Singular at `mod_freq_hz == 0`: uses double-`where` guard returning 0.',
        code='''def _fm_sideband_ratio(peak_dev_hz, mod_freq_hz):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fm_sideband_ratio"):
        return backend.ops.numpy.fm_sideband_ratio(peak_dev_hz, mod_freq_hz)
    peak_dev_hz = backend.ops.convert_to_tensor(peak_dev_hz)
    mod_freq_hz = backend.ops.convert_to_tensor(mod_freq_hz)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(peak_dev_hz.dtype, mod_freq_hz.dtype))
    peak_dev_hz = backend.ops.cast(peak_dev_hz, dtype)
    mod_freq_hz = backend.ops.cast(mod_freq_hz, dtype)
    pos = backend.ops.numpy.greater(mod_freq_hz, 0.0)
    safe_f = backend.ops.numpy.where(pos, mod_freq_hz, backend.ops.numpy.ones_like(mod_freq_hz))
    beta = backend.ops.numpy.divide(peak_dev_hz, safe_f)
    val = backend.ops.numpy.divide(1.0, backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.5, backend.ops.numpy.square(beta))))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='friis_received_power_dbm', module='numpy', signature='tx_dbm, path_loss_db', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Received power in dBm for 2 dBi Tx/Rx antennas: `tx_dbm + 4.0 - path_loss_db`.\n\nArguments:\n    tx_dbm: Transmit power (dBm).\n    path_loss_db: Path loss (dB).\n\nReturns:\n    Output tensor.',
        ref='x + 4.0 - y',
        spec='- Dtype: `dtypes.result_type(tx_dbm, path_loss_db)` promoted to float.\n- Elementwise.',
        code='''def _friis_received_power_dbm(tx_dbm, path_loss_db):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "friis_received_power_dbm"):
        return backend.ops.numpy.friis_received_power_dbm(tx_dbm, path_loss_db)
    tx_dbm = backend.ops.convert_to_tensor(tx_dbm)
    path_loss_db = backend.ops.convert_to_tensor(path_loss_db)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(tx_dbm.dtype, path_loss_db.dtype))
    tx_dbm = backend.ops.cast(tx_dbm, dtype)
    path_loss_db = backend.ops.cast(path_loss_db, dtype)
    return backend.ops.numpy.subtract(backend.ops.numpy.add(tx_dbm, 4.0), path_loss_db)''',
    ),
    dict(
        name='vswr_from_reflection', module='numpy', signature='gamma_mag', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Voltage standing wave ratio `(1 + |gamma|) / (1 - |gamma|)` for reflection magnitude `|gamma| < 1`.\n\nArguments:\n    gamma_mag: Reflection coefficient magnitude in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='(1.0 + np.abs(x)) / (1.0 - np.abs(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `gamma_mag`.\n- Elementwise.',
        code='''def _vswr_from_reflection(gamma_mag):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "vswr_from_reflection"):
        return backend.ops.numpy.vswr_from_reflection(gamma_mag)
    gamma_mag = backend.ops.convert_to_tensor(gamma_mag)
    dtype = dtypes.promote_to_float_dtype(gamma_mag.dtype)
    gamma_mag = backend.ops.cast(gamma_mag, dtype)
    g = backend.ops.numpy.abs(gamma_mag)
    return backend.ops.numpy.divide(backend.ops.numpy.add(1.0, g), backend.ops.numpy.subtract(1.0, g))''',
    ),
    dict(
        name='first_order_group_delay', module='numpy', signature='omega, tau', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Group delay of a first-order low-pass filter `tau / (1 + (omega * tau)^2)`.\n\nArguments:\n    omega: Angular frequency (rad/s, >= 0).\n    tau: Filter time constant (s, >= 0).\n\nReturns:\n    Output tensor.',
        ref='y / (1.0 + np.square(x * y))',
        spec='- Dtype: `dtypes.result_type(omega, tau)` promoted to float.\n- Elementwise; denominator >= 1.',
        code='''def _first_order_group_delay(omega, tau):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "first_order_group_delay"):
        return backend.ops.numpy.first_order_group_delay(omega, tau)
    omega = backend.ops.convert_to_tensor(omega)
    tau = backend.ops.convert_to_tensor(tau)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(omega.dtype, tau.dtype))
    omega = backend.ops.cast(omega, dtype)
    tau = backend.ops.cast(tau, dtype)
    return backend.ops.numpy.divide(tau, backend.ops.numpy.add(1.0, backend.ops.numpy.square(backend.ops.numpy.multiply(omega, tau))))''',
    ),

    # --- GEOMETRY (14) ---
    dict(
        name='cone_lateral_area', module='numpy', signature='radius, height', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Lateral surface area of a right circular cone `pi * radius * sqrt(radius^2 + height^2)`, guarding `r=0, h=0`.\n\nArguments:\n    radius: Base radius (>= 0).\n    height: Cone height (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where((x + y) > 0.0, 3.141592653589793 * x * np.sqrt(np.where((x + y) > 0.0, np.square(x) + np.square(y), 1.0)), 0.0)',
        spec='- Dtype: `dtypes.result_type(radius, height)` promoted to float.\n- Singular at `(0, 0)`: uses double-`where` guard returning 0.',
        code='''def _cone_lateral_area(radius, height):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cone_lateral_area"):
        return backend.ops.numpy.cone_lateral_area(radius, height)
    radius = backend.ops.convert_to_tensor(radius)
    height = backend.ops.convert_to_tensor(height)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(radius.dtype, height.dtype))
    radius = backend.ops.cast(radius, dtype)
    height = backend.ops.cast(height, dtype)
    r2h2 = backend.ops.numpy.add(backend.ops.numpy.square(radius), backend.ops.numpy.square(height))
    pos = backend.ops.numpy.greater(r2h2, 0.0)
    safe_sq = backend.ops.numpy.where(pos, r2h2, backend.ops.numpy.ones_like(r2h2))
    val = backend.ops.numpy.multiply(backend.ops.numpy.multiply(3.141592653589793, radius), backend.ops.numpy.sqrt(safe_sq))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='torus_volume', module='numpy', signature='major_r, minor_r', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Volume of a torus `2 * pi^2 * major_r * minor_r^2` (`2 * pi^2 = 19.739208802178716`).\n\nArguments:\n    major_r: Major radius (>= 0).\n    minor_r: Tube minor radius (>= 0).\n\nReturns:\n    Output tensor.',
        ref='19.739208802178716 * x * np.square(y)',
        spec='- Dtype: `dtypes.result_type(major_r, minor_r)` promoted to float.\n- Elementwise.',
        code='''def _torus_volume(major_r, minor_r):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "torus_volume"):
        return backend.ops.numpy.torus_volume(major_r, minor_r)
    major_r = backend.ops.convert_to_tensor(major_r)
    minor_r = backend.ops.convert_to_tensor(minor_r)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(major_r.dtype, minor_r.dtype))
    major_r = backend.ops.cast(major_r, dtype)
    minor_r = backend.ops.cast(minor_r, dtype)
    return backend.ops.numpy.multiply(19.739208802178716, backend.ops.numpy.multiply(major_r, backend.ops.numpy.square(minor_r)))''',
    ),
    dict(
        name='spherical_cap_volume', module='numpy', signature='radius, cap_height', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Volume of a spherical cap `(pi / 3) * cap_height^2 * (3 * radius - cap_height)` (`pi/3 = 1.0471975511965976`).\n\nArguments:\n    radius: Sphere radius (>= 0).\n    cap_height: Cap height (>= 0).\n\nReturns:\n    Output tensor.',
        ref='1.0471975511965976 * np.square(y) * (3.0 * x - y)',
        spec='- Dtype: `dtypes.result_type(radius, cap_height)` promoted to float.\n- Elementwise.',
        code='''def _spherical_cap_volume(radius, cap_height):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "spherical_cap_volume"):
        return backend.ops.numpy.spherical_cap_volume(radius, cap_height)
    radius = backend.ops.convert_to_tensor(radius)
    cap_height = backend.ops.convert_to_tensor(cap_height)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(radius.dtype, cap_height.dtype))
    radius = backend.ops.cast(radius, dtype)
    cap_height = backend.ops.cast(cap_height, dtype)
    term = backend.ops.numpy.subtract(backend.ops.numpy.multiply(3.0, radius), cap_height)
    return backend.ops.numpy.multiply(1.0471975511965976, backend.ops.numpy.multiply(backend.ops.numpy.square(cap_height), term))''',
    ),
    dict(
        name='frustum_cone_volume', module='numpy', signature='r1, r2', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Volume of a unit-height (`h = 1`) conical frustum `(pi / 3) * (r1^2 + r1*r2 + r2^2)`.\n\nArguments:\n    r1: Bottom radius (>= 0).\n    r2: Top radius (>= 0).\n\nReturns:\n    Output tensor.',
        ref='1.0471975511965976 * (np.square(x) + x * y + np.square(y))',
        spec='- Dtype: `dtypes.result_type(r1, r2)` promoted to float.\n- Elementwise.',
        code='''def _frustum_cone_volume(r1, r2):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "frustum_cone_volume"):
        return backend.ops.numpy.frustum_cone_volume(r1, r2)
    r1 = backend.ops.convert_to_tensor(r1)
    r2 = backend.ops.convert_to_tensor(r2)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(r1.dtype, r2.dtype))
    r1 = backend.ops.cast(r1, dtype)
    r2 = backend.ops.cast(r2, dtype)
    poly = backend.ops.numpy.add(backend.ops.numpy.add(backend.ops.numpy.square(r1), backend.ops.numpy.multiply(r1, r2)), backend.ops.numpy.square(r2))
    return backend.ops.numpy.multiply(1.0471975511965976, poly)''',
    ),
    dict(
        name='tetrahedron_regular_volume', module='numpy', signature='edge', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Volume of a regular tetrahedron `edge^3 / (6 * sqrt(2))` (`1/(6*sqrt(2)) = 0.11785113019775793`).\n\nArguments:\n    edge: Edge length (>= 0).\n\nReturns:\n    Output tensor.',
        ref='0.11785113019775793 * np.power(x, 3.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `edge`.\n- Elementwise.',
        code='''def _tetrahedron_regular_volume(edge):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "tetrahedron_regular_volume"):
        return backend.ops.numpy.tetrahedron_regular_volume(edge)
    edge = backend.ops.convert_to_tensor(edge)
    dtype = dtypes.promote_to_float_dtype(edge.dtype)
    edge = backend.ops.cast(edge, dtype)
    cube = backend.ops.numpy.multiply(edge, backend.ops.numpy.square(edge))
    return backend.ops.numpy.multiply(0.11785113019775793, cube)''',
    ),
    dict(
        name='icosahedron_volume', module='numpy', signature='edge', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Volume of a regular icosahedron `(5 * (3 + sqrt(5)) / 12) * edge^3` (`2.1816949906249124 * edge^3`).\n\nArguments:\n    edge: Edge length (>= 0).\n\nReturns:\n    Output tensor.',
        ref='2.1816949906249124 * np.power(x, 3.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `edge`.\n- Elementwise.',
        code='''def _icosahedron_volume(edge):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "icosahedron_volume"):
        return backend.ops.numpy.icosahedron_volume(edge)
    edge = backend.ops.convert_to_tensor(edge)
    dtype = dtypes.promote_to_float_dtype(edge.dtype)
    edge = backend.ops.cast(edge, dtype)
    cube = backend.ops.numpy.multiply(edge, backend.ops.numpy.square(edge))
    return backend.ops.numpy.multiply(2.1816949906249124, cube)''',
    ),
    dict(
        name='ellipse_eccentricity', module='numpy', signature='semi_major, semi_minor', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Eccentricity of an ellipse `sqrt(max(0, 1 - (semi_minor / semi_major)^2))`, guarding the branch where `semi_minor >= semi_major`.\n\nArguments:\n    semi_major: Semi-major axis (> 0).\n    semi_minor: Semi-minor axis (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > y, np.sqrt(np.where(x > y, 1.0 - np.square(y / x), 1.0)), 0.0)',
        spec='- Dtype: `dtypes.result_type(semi_major, semi_minor)` promoted to float.\n- Singular at `semi_major == semi_minor`: uses double-`where` guard returning 0.',
        code='''def _ellipse_eccentricity(semi_major, semi_minor):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ellipse_eccentricity"):
        return backend.ops.numpy.ellipse_eccentricity(semi_major, semi_minor)
    semi_major = backend.ops.convert_to_tensor(semi_major)
    semi_minor = backend.ops.convert_to_tensor(semi_minor)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(semi_major.dtype, semi_minor.dtype))
    semi_major = backend.ops.cast(semi_major, dtype)
    semi_minor = backend.ops.cast(semi_minor, dtype)
    diff = backend.ops.numpy.subtract(1.0, backend.ops.numpy.square(backend.ops.numpy.divide(semi_minor, semi_major)))
    pos = backend.ops.numpy.greater(diff, 0.0)
    safe_d = backend.ops.numpy.where(pos, diff, backend.ops.numpy.ones_like(diff))
    return backend.ops.numpy.where(pos, backend.ops.numpy.sqrt(safe_d), backend.ops.numpy.zeros_like(safe_d))''',
    ),
    dict(
        name='triangle_area_heron_half', module='numpy', signature='a, b', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Area of an isosceles triangle with equal sides `a` and base `min(b, 1.99 * a)`: `0.5 * b * sqrt(a^2 - (b/2)^2)` when `b < 2*a`, else `0.0`.\n\nArguments:\n    a: Equal side length (> 0).\n    b: Base length (> 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(2.0 * x > y, 0.5 * y * np.sqrt(np.where(2.0 * x > y, np.square(x) - 0.25 * np.square(y), 1.0)), 0.0)',
        spec='- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `b == 2*a`: uses double-`where` guard returning 0.',
        code='''def _triangle_area_heron_half(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "triangle_area_heron_half"):
        return backend.ops.numpy.triangle_area_heron_half(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    rad = backend.ops.numpy.subtract(backend.ops.numpy.square(a), backend.ops.numpy.multiply(0.25, backend.ops.numpy.square(b)))
    pos = backend.ops.numpy.greater(rad, 0.0)
    safe_r = backend.ops.numpy.where(pos, rad, backend.ops.numpy.ones_like(rad))
    area = backend.ops.numpy.multiply(backend.ops.numpy.multiply(0.5, b), backend.ops.numpy.sqrt(safe_r))
    return backend.ops.numpy.where(pos, area, backend.ops.numpy.zeros_like(area))''',
    ),
    dict(
        name='chord_length_from_angle', module='numpy', signature='radius, theta_rad', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Circle chord length `2 * radius * abs(sin(theta_rad / 2))`.\n\nArguments:\n    radius: Circle radius (>= 0).\n    theta_rad: Central angle in radians (>= 0).\n\nReturns:\n    Output tensor.',
        ref='2.0 * x * np.abs(np.sin(0.5 * y))',
        spec='- Dtype: `dtypes.result_type(radius, theta_rad)` promoted to float.\n- Elementwise.',
        code='''def _chord_length_from_angle(radius, theta_rad):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "chord_length_from_angle"):
        return backend.ops.numpy.chord_length_from_angle(radius, theta_rad)
    radius = backend.ops.convert_to_tensor(radius)
    theta_rad = backend.ops.convert_to_tensor(theta_rad)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(radius.dtype, theta_rad.dtype))
    radius = backend.ops.cast(radius, dtype)
    theta_rad = backend.ops.cast(theta_rad, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(2.0, radius), backend.ops.numpy.abs(backend.ops.numpy.sin(backend.ops.numpy.multiply(0.5, theta_rad))))''',
    ),
    dict(
        name='annulus_area', module='numpy', signature='r_outer, r_inner', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Signed-safe area of a circular annulus `pi * max(0, r_outer^2 - r_inner^2)`.\n\nArguments:\n    r_outer: Outer radius (>= 0).\n    r_inner: Inner radius (>= 0).\n\nReturns:\n    Output tensor.',
        ref='3.141592653589793 * np.maximum(0.0, np.square(x) - np.square(y))',
        spec='- Dtype: `dtypes.result_type(r_outer, r_inner)` promoted to float.\n- Clamped at 0 if `r_outer < r_inner`.',
        code='''def _annulus_area(r_outer, r_inner):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "annulus_area"):
        return backend.ops.numpy.annulus_area(r_outer, r_inner)
    r_outer = backend.ops.convert_to_tensor(r_outer)
    r_inner = backend.ops.convert_to_tensor(r_inner)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(r_outer.dtype, r_inner.dtype))
    r_outer = backend.ops.cast(r_outer, dtype)
    r_inner = backend.ops.cast(r_inner, dtype)
    diff = backend.ops.numpy.multiply(backend.ops.numpy.subtract(r_outer, r_inner), backend.ops.numpy.add(r_outer, r_inner))
    return backend.ops.numpy.multiply(3.141592653589793, backend.ops.numpy.maximum(diff, backend.ops.numpy.zeros_like(diff)))''',
    ),
    dict(
        name='great_circle_bearing_cos', module='numpy', signature='lat1_rad, lat2_rad', arity=2, domain='any',
        differentiable=True, float_output=True,
        docstring='Meridional chord factor `cos(lat1_rad) * cos(lat2_rad) * (1 - cos(0.5)) + sin(lat1_rad) * sin(lat2_rad)` for fixed `dlon = 0.5` rad.\n\nArguments:\n    lat1_rad: First latitude (rad).\n    lat2_rad: Second latitude (rad).\n\nReturns:\n    Output tensor.',
        ref='np.cos(x) * np.cos(y) * 0.12241743810962726 + np.sin(x) * np.sin(y)',
        spec='- Dtype: `dtypes.result_type(lat1_rad, lat2_rad)` promoted to float.\n- Constant `1 - cos(0.5) = 0.12241743810962726`.',
        code='''def _great_circle_bearing_cos(lat1_rad, lat2_rad):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "great_circle_bearing_cos"):
        return backend.ops.numpy.great_circle_bearing_cos(lat1_rad, lat2_rad)
    lat1_rad = backend.ops.convert_to_tensor(lat1_rad)
    lat2_rad = backend.ops.convert_to_tensor(lat2_rad)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(lat1_rad.dtype, lat2_rad.dtype))
    lat1_rad = backend.ops.cast(lat1_rad, dtype)
    lat2_rad = backend.ops.cast(lat2_rad, dtype)
    c_term = backend.ops.numpy.multiply(0.12241743810962726, backend.ops.numpy.multiply(backend.ops.numpy.cos(lat1_rad), backend.ops.numpy.cos(lat2_rad)))
    s_term = backend.ops.numpy.multiply(backend.ops.numpy.sin(lat1_rad), backend.ops.numpy.sin(lat2_rad))
    return backend.ops.numpy.add(c_term, s_term)''',
    ),
    dict(
        name='stereographic_scale_factor', module='numpy', signature='r_plane', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Conformal stereographic map scale factor `2 / (1 + r_plane^2)` on a unit sphere.\n\nArguments:\n    r_plane: Radial distance in projection plane (>= 0).\n\nReturns:\n    Output tensor.',
        ref='2.0 / (1.0 + np.square(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `r_plane`.\n- Elementwise.',
        code='''def _stereographic_scale_factor(r_plane):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "stereographic_scale_factor"):
        return backend.ops.numpy.stereographic_scale_factor(r_plane)
    r_plane = backend.ops.convert_to_tensor(r_plane)
    dtype = dtypes.promote_to_float_dtype(r_plane.dtype)
    r_plane = backend.ops.cast(r_plane, dtype)
    return backend.ops.numpy.divide(2.0, backend.ops.numpy.add(1.0, backend.ops.numpy.square(r_plane)))''',
    ),
    dict(
        name='parabola_arc_length_origin', module='numpy', signature='x', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Arc length of `y = 0.5 * x^2` from `0` to `x`: `0.5 * (x * sqrt(1 + x^2) + arcsinh(x))`.\n\nArguments:\n    x: Upper endpoint (>= 0).\n\nReturns:\n    Output tensor.',
        ref='0.5 * (x * np.sqrt(1.0 + np.square(x)) + np.arcsinh(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `x`.\n- Elementwise.',
        code='''def _parabola_arc_length_origin(x):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "parabola_arc_length_origin"):
        return backend.ops.numpy.parabola_arc_length_origin(x)
    x = backend.ops.convert_to_tensor(x)
    dtype = dtypes.promote_to_float_dtype(x.dtype)
    x = backend.ops.cast(x, dtype)
    term1 = backend.ops.numpy.multiply(x, backend.ops.numpy.sqrt(backend.ops.numpy.add(1.0, backend.ops.numpy.square(x))))
    return backend.ops.numpy.multiply(0.5, backend.ops.numpy.add(term1, backend.ops.numpy.arcsinh(x)))''',
    ),
    dict(
        name='law_of_cosines_120deg', module='numpy', signature='a, b', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Third side of a triangle with included angle 120 degrees: `sqrt(a^2 + a*b + b^2)`, returning `0.0` at `(0, 0)` with finite gradients.\n\nArguments:\n    a: First side length (>= 0).\n    b: Second side length (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where((np.square(x) + x * y + np.square(y)) > 0.0, np.sqrt(np.where((np.square(x) + x * y + np.square(y)) > 0.0, np.square(x) + x * y + np.square(y), 1.0)), 0.0)',
        spec='- Dtype: `dtypes.result_type(a, b)` promoted to float.\n- Singular at `(0, 0)`: uses double-`where` guard returning 0.',
        code='''def _law_of_cosines_120deg(a, b):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "law_of_cosines_120deg"):
        return backend.ops.numpy.law_of_cosines_120deg(a, b)
    a = backend.ops.convert_to_tensor(a)
    b = backend.ops.convert_to_tensor(b)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(a.dtype, b.dtype))
    a = backend.ops.cast(a, dtype)
    b = backend.ops.cast(b, dtype)
    s2 = backend.ops.numpy.add(backend.ops.numpy.add(backend.ops.numpy.square(a), backend.ops.numpy.multiply(a, b)), backend.ops.numpy.square(b))
    pos = backend.ops.numpy.greater(s2, 0.0)
    safe_s2 = backend.ops.numpy.where(pos, s2, backend.ops.numpy.ones_like(s2))
    return backend.ops.numpy.where(pos, backend.ops.numpy.sqrt(safe_s2), backend.ops.numpy.zeros_like(safe_s2))''',
    ),

    # --- BIOLOGY / ECOLOGY (16) ---
    dict(
        name='holling_type2_predation', module='numpy', signature='prey_density', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Holling Type-II functional response `(0.8 * prey_density) / (1 + 0.8 * 0.25 * prey_density)`.\n\nArguments:\n    prey_density: Prey density (>= 0).\n\nReturns:\n    Output tensor.',
        ref='(0.8 * x) / (1.0 + 0.2 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `prey_density`.\n- Elementwise.',
        code='''def _holling_type2_predation(prey_density):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "holling_type2_predation"):
        return backend.ops.numpy.holling_type2_predation(prey_density)
    prey_density = backend.ops.convert_to_tensor(prey_density)
    dtype = dtypes.promote_to_float_dtype(prey_density.dtype)
    prey_density = backend.ops.cast(prey_density, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(0.8, prey_density), backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.2, prey_density)))''',
    ),
    dict(
        name='holling_type3_predation', module='numpy', signature='prey_density', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Holling Type-III sigmoidal functional response `(1.2 * prey_density^2) / (4 + prey_density^2)`.\n\nArguments:\n    prey_density: Prey density (>= 0).\n\nReturns:\n    Output tensor.',
        ref='(1.2 * np.square(x)) / (4.0 + np.square(x))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `prey_density`.\n- Elementwise.',
        code='''def _holling_type3_predation(prey_density):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "holling_type3_predation"):
        return backend.ops.numpy.holling_type3_predation(prey_density)
    prey_density = backend.ops.convert_to_tensor(prey_density)
    dtype = dtypes.promote_to_float_dtype(prey_density.dtype)
    prey_density = backend.ops.cast(prey_density, dtype)
    n2 = backend.ops.numpy.square(prey_density)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(1.2, n2), backend.ops.numpy.add(4.0, n2))''',
    ),
    dict(
        name='beverton_holt_recruitment', module='numpy', signature='spawners', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Beverton-Holt fish stock recruitment `(3.5 * spawners) / (1 + 0.02 * spawners)`.\n\nArguments:\n    spawners: Spawning biomass (>= 0).\n\nReturns:\n    Output tensor.',
        ref='(3.5 * x) / (1.0 + 0.02 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `spawners`.\n- Elementwise.',
        code='''def _beverton_holt_recruitment(spawners):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "beverton_holt_recruitment"):
        return backend.ops.numpy.beverton_holt_recruitment(spawners)
    spawners = backend.ops.convert_to_tensor(spawners)
    dtype = dtypes.promote_to_float_dtype(spawners.dtype)
    spawners = backend.ops.cast(spawners, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.multiply(3.5, spawners), backend.ops.numpy.add(1.0, backend.ops.numpy.multiply(0.02, spawners)))''',
    ),
    dict(
        name='ricker_spawner_recruit', module='numpy', signature='spawners', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Ricker stock-recruitment curve `2.4 * spawners * exp(-0.05 * spawners)`.\n\nArguments:\n    spawners: Spawning stock (>= 0).\n\nReturns:\n    Output tensor.',
        ref='2.4 * x * np.exp(-0.05 * x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `spawners`.\n- Elementwise.',
        code='''def _ricker_spawner_recruit(spawners):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "ricker_spawner_recruit"):
        return backend.ops.numpy.ricker_spawner_recruit(spawners)
    spawners = backend.ops.convert_to_tensor(spawners)
    dtype = dtypes.promote_to_float_dtype(spawners.dtype)
    spawners = backend.ops.cast(spawners, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(2.4, spawners), backend.ops.numpy.exp(backend.ops.numpy.multiply(-0.05, spawners)))''',
    ),
    dict(
        name='hardy_weinberg_het', module='numpy', signature='allele_freq', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Hardy-Weinberg equilibrium heterozygote frequency `2 * p * (1 - p)`.\n\nArguments:\n    allele_freq: Allele frequency p in [0, 1].\n\nReturns:\n    Output tensor.',
        ref='2.0 * x * (1.0 - x)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `allele_freq`.\n- Elementwise.',
        code='''def _hardy_weinberg_het(allele_freq):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "hardy_weinberg_het"):
        return backend.ops.numpy.hardy_weinberg_het(allele_freq)
    allele_freq = backend.ops.convert_to_tensor(allele_freq)
    dtype = dtypes.promote_to_float_dtype(allele_freq.dtype)
    allele_freq = backend.ops.cast(allele_freq, dtype)
    return backend.ops.numpy.multiply(backend.ops.numpy.multiply(2.0, allele_freq), backend.ops.numpy.subtract(1.0, allele_freq))''',
    ),
    dict(
        name='allometric_bone_diameter', module='numpy', signature='body_mass_kg', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Allometric limb-bone scaling `0.012 * body_mass_kg^(3/8)` in meters for `body_mass_kg > 0`, returning `0.0` at `0`.\n\nArguments:\n    body_mass_kg: Body mass (kg, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 0.0, 0.012 * np.power(np.where(x > 0.0, x, 1.0), 0.375), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `body_mass_kg`.\n- Singular derivative at `body_mass_kg == 0`: uses double-`where` guard returning 0.',
        code='''def _allometric_bone_diameter(body_mass_kg):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "allometric_bone_diameter"):
        return backend.ops.numpy.allometric_bone_diameter(body_mass_kg)
    body_mass_kg = backend.ops.convert_to_tensor(body_mass_kg)
    dtype = dtypes.promote_to_float_dtype(body_mass_kg.dtype)
    body_mass_kg = backend.ops.cast(body_mass_kg, dtype)
    pos = backend.ops.numpy.greater(body_mass_kg, 0.0)
    safe_m = backend.ops.numpy.where(pos, body_mass_kg, backend.ops.numpy.ones_like(body_mass_kg))
    val = backend.ops.numpy.multiply(0.012, backend.ops.numpy.power(safe_m, 0.375))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='fridericia_corrected_qt', module='numpy', signature='qt_ms, rr_sec', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Fridericia ECG QTc interval `qt_ms / rr_sec^(1/3)` for `rr_sec > 0`, returning `0.0` at `rr_sec == 0`.\n\nArguments:\n    qt_ms: Measured QT interval (ms, >= 0).\n    rr_sec: RR interval (s, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(y > 0.0, x / np.cbrt(np.where(y > 0.0, y, 1.0)), 0.0)',
        spec='- Dtype: `dtypes.result_type(qt_ms, rr_sec)` promoted to float.\n- Singular at `rr_sec == 0`: uses double-`where` guard returning 0.',
        code='''def _fridericia_corrected_qt(qt_ms, rr_sec):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "fridericia_corrected_qt"):
        return backend.ops.numpy.fridericia_corrected_qt(qt_ms, rr_sec)
    qt_ms = backend.ops.convert_to_tensor(qt_ms)
    rr_sec = backend.ops.convert_to_tensor(rr_sec)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(qt_ms.dtype, rr_sec.dtype))
    qt_ms = backend.ops.cast(qt_ms, dtype)
    rr_sec = backend.ops.cast(rr_sec, dtype)
    pos = backend.ops.numpy.greater(rr_sec, 0.0)
    safe_rr = backend.ops.numpy.where(pos, rr_sec, backend.ops.numpy.ones_like(rr_sec))
    val = backend.ops.numpy.divide(qt_ms, backend.ops.numpy.power(safe_rr, 0.3333333333333333))
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='mean_arterial_pressure', module='numpy', signature='systolic, diastolic', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Mean arterial blood pressure `(systolic + 2 * diastolic) / 3`.\n\nArguments:\n    systolic: Systolic pressure (mmHg, >= 0).\n    diastolic: Diastolic pressure (mmHg, >= 0).\n\nReturns:\n    Output tensor.',
        ref='(x + 2.0 * y) / 3.0',
        spec='- Dtype: `dtypes.result_type(systolic, diastolic)` promoted to float.\n- Elementwise.',
        code='''def _mean_arterial_pressure(systolic, diastolic):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "mean_arterial_pressure"):
        return backend.ops.numpy.mean_arterial_pressure(systolic, diastolic)
    systolic = backend.ops.convert_to_tensor(systolic)
    diastolic = backend.ops.convert_to_tensor(diastolic)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(systolic.dtype, diastolic.dtype))
    systolic = backend.ops.cast(systolic, dtype)
    diastolic = backend.ops.cast(diastolic, dtype)
    return backend.ops.numpy.divide(backend.ops.numpy.add(systolic, backend.ops.numpy.multiply(2.0, diastolic)), 3.0)''',
    ),
    dict(
        name='cockcroft_gault_crcl', module='numpy', signature='age_yr, serum_cr', arity=2, domain='positive',
        differentiable=True, float_output=True,
        docstring='Cockcroft-Gault creatinine clearance for a 70 kg male: `(140 - age_yr) * 70 / (72 * serum_cr)`.\n\nArguments:\n    age_yr: Patient age (years, > 0).\n    serum_cr: Serum creatinine (mg/dL, > 0).\n\nReturns:\n    Output tensor.',
        ref='(140.0 - x) * 70.0 / (72.0 * y)',
        spec='- Dtype: `dtypes.result_type(age_yr, serum_cr)` promoted to float.\n- Elementwise.',
        code='''def _cockcroft_gault_crcl(age_yr, serum_cr):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "cockcroft_gault_crcl"):
        return backend.ops.numpy.cockcroft_gault_crcl(age_yr, serum_cr)
    age_yr = backend.ops.convert_to_tensor(age_yr)
    serum_cr = backend.ops.convert_to_tensor(serum_cr)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(age_yr.dtype, serum_cr.dtype))
    age_yr = backend.ops.cast(age_yr, dtype)
    serum_cr = backend.ops.cast(serum_cr, dtype)
    num = backend.ops.numpy.multiply(backend.ops.numpy.subtract(140.0, age_yr), 70.0)
    den = backend.ops.numpy.multiply(72.0, serum_cr)
    return backend.ops.numpy.divide(num, den)''',
    ),
    dict(
        name='emax_pharmacodynamic', module='numpy', signature='conc, ec50', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Pharmacodynamic Emax dose-response `(100 * conc) / (ec50 + conc)`, returning `0.0` when `ec50 + conc == 0`.\n\nArguments:\n    conc: Drug concentration (>= 0).\n    ec50: Half-maximal concentration (>= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where((x + y) > 0.0, 100.0 * x / np.where((x + y) > 0.0, x + y, 1.0), 0.0)',
        spec='- Dtype: `dtypes.result_type(conc, ec50)` promoted to float.\n- Singular at `(0, 0)`: uses double-`where` guard returning 0.',
        code='''def _emax_pharmacodynamic(conc, ec50):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "emax_pharmacodynamic"):
        return backend.ops.numpy.emax_pharmacodynamic(conc, ec50)
    conc = backend.ops.convert_to_tensor(conc)
    ec50 = backend.ops.convert_to_tensor(ec50)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(conc.dtype, ec50.dtype))
    conc = backend.ops.cast(conc, dtype)
    ec50 = backend.ops.cast(ec50, dtype)
    den = backend.ops.numpy.add(ec50, conc)
    pos = backend.ops.numpy.greater(den, 0.0)
    safe_d = backend.ops.numpy.where(pos, den, backend.ops.numpy.ones_like(den))
    val = backend.ops.numpy.divide(backend.ops.numpy.multiply(100.0, conc), safe_d)
    return backend.ops.numpy.where(pos, val, backend.ops.numpy.zeros_like(val))''',
    ),
    dict(
        name='bohr_p50_shift', module='numpy', signature='ph', arity=1, domain='positive',
        differentiable=True, float_output=True,
        docstring='Hemoglobin oxygen P50 (mmHg) shifted by blood pH via Bohr effect: `26.8 * 10^(-0.48 * (ph - 7.4))`.\n\nArguments:\n    ph: Arterial blood pH (> 0).\n\nReturns:\n    Output tensor.',
        ref='26.8 * np.power(10.0, -0.48 * (x - 7.4))',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `ph`.\n- Elementwise.',
        code='''def _bohr_p50_shift(ph):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "bohr_p50_shift"):
        return backend.ops.numpy.bohr_p50_shift(ph)
    ph = backend.ops.convert_to_tensor(ph)
    dtype = dtypes.promote_to_float_dtype(ph.dtype)
    ph = backend.ops.cast(ph, dtype)
    expo = backend.ops.numpy.multiply(-1.105240844637142, backend.ops.numpy.subtract(ph, 7.4))
    return backend.ops.numpy.multiply(26.8, backend.ops.numpy.exp(expo))''',
    ),
    dict(
        name='lif_firing_rate', module='numpy', signature='current_na', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Leaky integrate-and-fire neuron firing rate (Hz) with `I_th = 1.0` nA, `tau_m = 0.02` s, `tau_ref = 0.002` s: `1 / (0.002 - 0.02 * ln(1 - 1 / current_na))` for `current_na > 1`, else `0.0`.\n\nArguments:\n    current_na: Input current (nA, >= 0).\n\nReturns:\n    Output tensor.',
        ref='np.where(x > 1.0, 1.0 / (0.002 - 0.02 * np.log(1.0 - 1.0 / np.where(x > 1.0, x, 2.0))), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `current_na`.\n- Singular for `current_na <= 1`: uses double-`where` guard returning 0.',
        code='''def _lif_firing_rate(current_na):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "lif_firing_rate"):
        return backend.ops.numpy.lif_firing_rate(current_na)
    current_na = backend.ops.convert_to_tensor(current_na)
    dtype = dtypes.promote_to_float_dtype(current_na.dtype)
    current_na = backend.ops.cast(current_na, dtype)
    above = backend.ops.numpy.greater(current_na, 1.0)
    safe_i = backend.ops.numpy.where(above, current_na, backend.ops.numpy.full_like(current_na, 2.0))
    isi = backend.ops.numpy.subtract(0.002, backend.ops.numpy.multiply(0.02, backend.ops.numpy.log1p(backend.ops.numpy.negative(backend.ops.numpy.divide(1.0, safe_i)))))
    rate = backend.ops.numpy.divide(1.0, isi)
    return backend.ops.numpy.where(above, rate, backend.ops.numpy.zeros_like(rate))''',
    ),
    dict(
        name='shannon_wiener_diversity', module='numpy', signature='counts', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Shannon-Wiener ecological diversity index `-sum(p_i * ln(p_i))` along the last axis where `p_i = counts / sum(counts)`, guarding `0` counts and `0` totals.\n\nArguments:\n    counts: Non-negative species abundance tensor.\n\nReturns:\n    Output tensor.',
        ref='np.where(np.sum(x, axis=-1) > 0.0, -np.sum(np.where(x > 0.0, (x / np.where(np.sum(x, axis=-1, keepdims=True) > 0.0, np.sum(x, axis=-1, keepdims=True), 1.0)) * np.log(np.where(x > 0.0, x / np.where(np.sum(x, axis=-1, keepdims=True) > 0.0, np.sum(x, axis=-1, keepdims=True), 1.0), 1.0)), 0.0), axis=-1), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `counts`.\n- Reduces along `axis=-1`; singular at `0` counts and `0` total, guarded with double-`where`.',
        code='''def _shannon_wiener_diversity(counts):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "shannon_wiener_diversity"):
        return backend.ops.numpy.shannon_wiener_diversity(counts)
    counts = backend.ops.convert_to_tensor(counts)
    dtype = dtypes.promote_to_float_dtype(counts.dtype)
    counts = backend.ops.cast(counts, dtype)
    tot = backend.ops.numpy.sum(counts, axis=-1, keepdims=True)
    tot_pos = backend.ops.numpy.greater(tot, 0.0)
    safe_tot = backend.ops.numpy.where(tot_pos, tot, backend.ops.numpy.ones_like(tot))
    p = backend.ops.numpy.divide(counts, safe_tot)
    p_pos = backend.ops.numpy.greater(p, 0.0)
    safe_p = backend.ops.numpy.where(p_pos, p, backend.ops.numpy.ones_like(p))
    term = backend.ops.numpy.where(p_pos, backend.ops.numpy.multiply(safe_p, backend.ops.numpy.log(safe_p)), backend.ops.numpy.zeros_like(safe_p))
    div = backend.ops.numpy.negative(backend.ops.numpy.sum(term, axis=-1, keepdims=True))
    res = backend.ops.numpy.where(tot_pos, div, backend.ops.numpy.zeros_like(div))
    return backend.ops.numpy.squeeze(res, axis=-1)''',
    ),
    dict(
        name='simpson_gini_index', module='numpy', signature='counts', arity=1, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Gini-Simpson biodiversity index `1 - sum((counts / sum(counts))^2)` along the last axis, returning `0.0` when `sum(counts) == 0`.\n\nArguments:\n    counts: Non-negative species abundance tensor.\n\nReturns:\n    Output tensor.',
        ref='np.where(np.sum(x, axis=-1) > 0.0, 1.0 - np.sum(np.square(x / np.where(np.sum(x, axis=-1, keepdims=True) > 0.0, np.sum(x, axis=-1, keepdims=True), 1.0)), axis=-1), 0.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `counts`.\n- Reduces along `axis=-1`; singular when total is 0, guarded with double-`where`.',
        code='''def _simpson_gini_index(counts):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "simpson_gini_index"):
        return backend.ops.numpy.simpson_gini_index(counts)
    counts = backend.ops.convert_to_tensor(counts)
    dtype = dtypes.promote_to_float_dtype(counts.dtype)
    counts = backend.ops.cast(counts, dtype)
    tot = backend.ops.numpy.sum(counts, axis=-1, keepdims=True)
    tot_pos = backend.ops.numpy.greater(tot, 0.0)
    safe_tot = backend.ops.numpy.where(tot_pos, tot, backend.ops.numpy.ones_like(tot))
    p = backend.ops.numpy.divide(counts, safe_tot)
    idx = backend.ops.numpy.subtract(1.0, backend.ops.numpy.sum(backend.ops.numpy.square(p), axis=-1, keepdims=True))
    res = backend.ops.numpy.where(tot_pos, idx, backend.ops.numpy.zeros_like(idx))
    return backend.ops.numpy.squeeze(res, axis=-1)''',
    ),
    dict(
        name='soil_adjusted_vi', module='numpy', signature='nir, red', arity=2, domain='nonneg',
        differentiable=True, float_output=True,
        docstring='Soil-Adjusted Vegetation Index `1.5 * (nir - red) / (nir + red + 0.5)` (`L = 0.5`).\n\nArguments:\n    nir: Near-infrared reflectance (>= 0).\n    red: Red reflectance (>= 0).\n\nReturns:\n    Output tensor.',
        ref='1.5 * (x - y) / (x + y + 0.5)',
        spec='- Dtype: `dtypes.result_type(nir, red)` promoted to float.\n- Elementwise; denominator >= 0.5.',
        code='''def _soil_adjusted_vi(nir, red):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "soil_adjusted_vi"):
        return backend.ops.numpy.soil_adjusted_vi(nir, red)
    nir = backend.ops.convert_to_tensor(nir)
    red = backend.ops.convert_to_tensor(red)
    dtype = dtypes.promote_to_float_dtype(dtypes.result_type(nir.dtype, red.dtype))
    nir = backend.ops.cast(nir, dtype)
    red = backend.ops.cast(red, dtype)
    num = backend.ops.numpy.multiply(1.5, backend.ops.numpy.subtract(nir, red))
    den = backend.ops.numpy.add(backend.ops.numpy.add(nir, red), 0.5)
    return backend.ops.numpy.divide(num, den)''',
    ),
    dict(
        name='jukes_cantor_distance', module='numpy', signature='p_diff', arity=1, domain='unit',
        differentiable=True, float_output=True,
        docstring='Jukes-Cantor evolutionary nucleotide distance `-0.75 * ln(1 - (4/3) * p_diff)` for `p_diff < 0.75`, clamped to `10.0` for `p_diff >= 0.75`.\n\nArguments:\n    p_diff: Observed proportion of differing sites in [0, 1).\n\nReturns:\n    Output tensor.',
        ref='np.where(x < 0.75, -0.75 * np.log1p(-4.0 / 3.0 * np.where(x < 0.75, x, 0.0)), 10.0)',
        spec='- Dtype: `dtypes.promote_to_float_dtype` on `p_diff`.\n- Singular for `p_diff >= 0.75`: uses double-`where` guard returning 10.0.',
        code='''def _jukes_cantor_distance(p_diff):
    if not config._use_backend_agnostic_ops() and hasattr(backend.ops.numpy, "jukes_cantor_distance"):
        return backend.ops.numpy.jukes_cantor_distance(p_diff)
    p_diff = backend.ops.convert_to_tensor(p_diff)
    dtype = dtypes.promote_to_float_dtype(p_diff.dtype)
    p_diff = backend.ops.cast(p_diff, dtype)
    valid = backend.ops.numpy.less(p_diff, 0.75)
    safe_p = backend.ops.numpy.where(valid, p_diff, backend.ops.numpy.zeros_like(p_diff))
    arg = backend.ops.numpy.multiply(-1.3333333333333333, safe_p)
    dist = backend.ops.numpy.multiply(-0.75, backend.ops.numpy.log1p(arg))
    cap = backend.ops.numpy.full_like(dist, 10.0)
    return backend.ops.numpy.where(valid, dist, cap)''',
    ),
]