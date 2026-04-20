import numpy as np

def safe_normalize_weights(weights):
    """Normalize weights and fall back to uniform if degenerate."""
    w = np.asarray(weights, dtype=float)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.clip(w, 0.0, None)
    s = np.sum(w)
    if not np.isfinite(s) or s <= 0.0:
        return np.ones_like(w) / len(w)
    return w / s

class TargetTrack:
    """
    This is a data structure for representing tracked targets
    """
    def __init__(self, n_particles: int, x0=None, label=None):
        self.n_particles = n_particles
        self.mean_state = None
        self.cov_state = None
        self.weights = np.ones(n_particles)
        self.particles = None
        self.label = label
        self.weight_sum = 1.0
        self.ess = float(n_particles)
        
        if x0 is not None:
            x0 = x0 + np.random.normal(np.zeros(3), np.ones(3))
            pos = np.random.normal(x0, np.ones(3), size=(n_particles, 3))
            vel = np.random.normal(np.zeros(3), np.ones(3), size=(n_particles, 3))
            labels = np.ones((n_particles,1)) * label
            self.particles = np.hstack([pos, vel, labels])
            self.mean_state = x0
        else:
            pos = np.random.uniform([-20,-20,0], [20,20,25], size=(n_particles, 3))
            vel = np.random.normal([0,0,0], [1,1,1], size=(n_particles, 3))
            labels = np.ones((n_particles,1)) * label
            self.particles = np.hstack([pos, vel, labels])
            self.mean_state = np.random.normal(np.zeros(3), np.ones(3))
    
    def update(self, weights, particles):
        """
        Update track after particle filter update
        """
        self.particles = particles
        # Normalize robustly to avoid NaN / zero-sum collapse.
        self.weights = safe_normalize_weights(weights)
        self.weight_sum = float(np.sum(self.weights))
        # Effective sample size, useful for optional diagnostics.
        self.ess = float(1.0 / np.sum(self.weights * self.weights))

        # Weighted mean state only; full covariance and per-step history were
        # unused and expensive for runtime.
        self.mean_state = np.sum(self.particles * self.weights.reshape(-1, 1), axis=0)
        self.cov_state = None

        # Resampling step and reset weights.
        indices = systematic_resample(self.weights)
        self.particles = self.particles[indices, :]
        self.weights = np.ones(self.n_particles) / self.n_particles


def systematic_resample(weights):
    n = len(weights)
    positions = (np.arange(n) + np.random.uniform(0, 1)) / n

    indices = np.zeros(n, 'i')
    cumsum = np.cumsum(weights)
    i, j = 0, 0
    while i < n:
        if positions[i] < cumsum[j]:
            indices[i] = j
            i += 1
        else:
            j += 1
    return indices


def stratified_resample(weights):
    n = len(weights)
    positions = (np.random.uniform(0, 1, n) + np.arange(n)) / n
    return create_indices(positions, weights)


def residual_resample(weights):
    n = len(weights)
    indices = np.zeros(n, np.uint32)
    # take int(N*w) copies of each weight
    num_copies = (n * weights).astype(np.uint32)
    k = 0
    for i in range(n):
        for _ in range(num_copies[i]):  # make n copies
            indices[k] = i
            k += 1
    # use multinormial resample on the residual to fill up the rest.
    residual = weights - num_copies  # get fractional part
    residual /= np.sum(residual)
    cumsum = np.cumsum(residual)
    cumsum[-1] = 1
    indices[k:n] = np.searchsorted(cumsum, np.random.uniform(0, 1, n - k))
    return indices


def create_indices(positions, weights):
    n = len(weights)
    indices = np.zeros(n, np.uint32)
    cumsum = np.cumsum(weights)
    i, j = 0, 0
    while i < n:
        if positions[i] < cumsum[j]:
            indices[i] = j
            i += 1
        else:
            j += 1

    return indices


### end rlabbe's resampling functions

def squared_error(x, y, sigma=1):
    """
    Use gaussian probability distribution
    x is the measurements, and y is the mean
    """  
    # Use only pixel coordinates (u, v) for likelihood.
    # The 3rd entry is a label flag and should not contribute to geometric error.
    x = np.asarray(x)[..., :2]
    y = np.asarray(y)[..., :2]
    dx = (x - y) ** 2
    d = np.ma.sum(dx, axis=1)
    return np.exp(-d / (2.0 * sigma ** 2)) / np.sqrt(2 * np.pi * sigma**2)


def msmt_association(measurements, map_hypothesis, sigma=30):
    """
    Parameters:
    -----------
    measurements: shape: (n_measurements, 2+1)
        From the m-th camera, 
    map_hypothesis: shape: (n_targets, 2+1)
        State hypothesis on cameras at t-1 of all tracked objects, 

    RETURN:
    msmt_m: 
        Associated measurements of m-th camera, order in the same way as the targets. |msmt_m[i] <-> tracks[i]|
    """

    msmt_m = []
    argmaxes = []
    # Filter out invalid measurements once up front.
    finite = np.isfinite(measurements[:, 0]) & np.isfinite(measurements[:, 1])
    in_image = (measurements[:, 0] >= 0) & (measurements[:, 1] >= 0)
    valid = measurements[finite & in_image]
    if len(valid) == 0:
        return np.array([[-1, -1, -1] for _ in map_hypothesis]), []

    for hi in map_hypothesis:
        w = squared_error(valid, hi, sigma=sigma)
        argmax_w = np.argmax(w)
        argmaxes.append(argmax_w)
        msmt_m.append(valid[argmax_w])
    
    return np.array(msmt_m), argmaxes

def observe_fn(cam_group, particles):
    """
    Parameters:
        @ particles : all particles of a track
    Returns:
        @ hypothesis from x using the camera projection matrix
        This returns list of arrays which corresponds to hypothesis of particles on each camera
        |hypo[i] <-> camera[i]|
    """
    pos = particles[:, 0:3]
    labels = particles[:, -1]
    hypothesis = cam_group.get_group_measurement(pos, labels)
    return hypothesis

def weight_fn(msmt, hypo, sigma, verbose=False):
    """
    Iterate through each camera and update posterior weights in log space.
    @ msmt: [{yj}_0, {yj}_1, ...{yj}_n]    n cameras
    @ hypo: [bearing_0, bearing_1, ....bearing_n]   n_cameras
    """
    if len(hypo) == 0:
        return np.array([], dtype=float)

    n_particles = hypo[0].shape[0]
    log_weights = np.zeros(n_particles, dtype=float)
    valid_cam_count = 0

    sigma2 = float(sigma) * float(sigma)
    for zi, hi in zip(msmt, hypo):
        if (zi[0] < 0) or (zi[1] < 0) or (not np.isfinite(zi[0])) or (not np.isfinite(zi[1])):
            continue
        valid_cam_count += 1
        diff = hi[:, :2] - zi[:2]
        err2 = np.sum(diff * diff, axis=1)
        log_weights += -0.5 * err2 / max(sigma2, 1e-12)

    if valid_cam_count == 0:
        return np.ones(n_particles, dtype=float) / n_particles

    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    if verbose:
        print(np.sum(weights))
    return safe_normalize_weights(weights)


def per_camera_weight_fn(msmt, hypo, sigma):
    """
    Per-camera normalized weights over the same particle set.
    Used only for visualization of each camera contribution.
    """
    if len(hypo) == 0:
        return []

    n_particles = hypo[0].shape[0]
    sigma2 = float(sigma) * float(sigma)
    per_cam_weights = []

    for zi, hi in zip(msmt, hypo):
        if (zi[0] < 0) or (zi[1] < 0) or (not np.isfinite(zi[0])) or (not np.isfinite(zi[1])):
            per_cam_weights.append(np.ones(n_particles, dtype=float) / n_particles)
            continue

        diff = hi[:, :2] - zi[:2]
        err2 = np.sum(diff * diff, axis=1)
        log_w = -0.5 * err2 / max(sigma2, 1e-12)
        log_w -= np.max(log_w)
        per_cam_weights.append(safe_normalize_weights(np.exp(log_w)))

    return per_cam_weights

def resample(weights_):
    n = len(weights_)
    indices = np.random.choice(n, n, p=weights_)
    return indices

def dynamics_d(x, sigma=1, dt=0.1, pos_sigma=0.0):
    """
    Discrete constant-velocity dynamics, preserving the label state.
    """
    x_next = np.array(x, dtype=float, copy=True)
    x_next[:, 0:3] += float(dt) * x[:, 3:6]
    if pos_sigma > 0.0:
        x_next[:, 0:3] += np.random.normal(0.0, float(pos_sigma), size=(x.shape[0], 3))
    x_next[:, 3:6] += np.random.normal(0.0, sigma, size=(x.shape[0], 3))
    return x_next
