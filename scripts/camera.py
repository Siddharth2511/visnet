import numpy as np

def cart2hom(points):
    """
    points shape should be (3, n)
    """
    n_points = points.shape[1]
    return np.vstack([points, np.ones(n_points)])

def hom2cart(coord):
    coord = coord[0:-1]/coord[-1]
    return coord

class Camera:
    def __init__(self, K, pose, image_size=(1600, 1200)):
        self.K = K
        self.T_cam = pose
        self.image_width = int(image_size[0])
        self.image_height = int(image_size[1])

        self.range = 25 # meters
        self.fov = np.deg2rad(90) #degrees, both directions

    def update_pose(self, pose):
        self.T_cam = pose
    
    def _project_points(self, points):
        # points shape should be (3, n)
        points_h = np.vstack([points, np.ones((1,points.shape[1]))])
        points_fcam = self.T_cam.M @ points_h
        depth = points_fcam[2, :]
        with np.errstate(divide='ignore', invalid='ignore'):
            points_fcam = points_fcam[0:3, :] / depth
        points_fcam[:, depth <= 1e-6] = np.nan
        pix_pts = self.K @ points_fcam
        return pix_pts[0:2, :]
    
    def _get_distance(self, target_pos):
        """
        !!!Should not be used directly in estimation!!!
        target_pos: (n, 3)
        """
        # In this SE3 representation, c is already camera center in world frame.
        cam_center_world = self.T_cam.c
        dist = np.linalg.norm(target_pos - cam_center_world, axis=1)
        return dist
    
    def get_bearing(self, target_pos):
        """
        Check if projectd pixel is within the picture bounds
        target_pos should be (3, n) shaped
        """        
        bearing = self._project_points(target_pos)
        
        mask = (
            np.isfinite(bearing[0])
            & np.isfinite(bearing[1])
            & (bearing[0] >= 0.0)
            & (bearing[0] < self.image_width)
            & (bearing[1] >= 0.0)
            & (bearing[1] < self.image_height)
        )
        indices = np.where(mask==False)[0] # Find the indices of target that are out of bound
        
        # n = bearing.shape[1]
        # add noise to the pixel locations due to varying bounding box size
        # bearing = bearing + np.random.normal(0, 5, size=(2, n))
        
        bearing[:, indices] = np.array([-1, -1]).reshape(2,1)
        return bearing, indices
        
    def add_pixel_noise(self, pixel_coord, sigma=5):
        return pixel_coord + np.random.normal(0, sigma, size=[1,2])
    
    def get_measurement(self, targets, labels=None):
        """
        Bearing measurements in pixel coordinate (and target identity: drone, bird, unknown) 
        The input here is temporary until we have trained the neural net to actually identify targets
        """
        bearing, oob_indices = self.get_bearing(targets.T)

        dist = self._get_distance(targets)
        dist_mask = dist > self.range
        oor_indices = np.where(dist_mask==True) # find targets that are out of range

        # Never mutate caller-owned labels (PF particle state can alias this array).
        labels_out = np.array(labels, copy=True)
        labels_out[oob_indices] = -1
        labels_out[oor_indices] = -1
        msmts = np.vstack([bearing, labels_out])

        return msmts.T  

class CamGroup():
    def __init__(self, cam_params, cam_poses, image_sizes=None):
        self.n_cams = len(cam_poses)
        self.cam_params = cam_params
        self.cam_poses = cam_poses
        if image_sizes is None:
            image_sizes = [(1600, 1200)] * self.n_cams

        self.cam_nodes = []
        for i in range(self.n_cams):
            self.cam_nodes.append(Camera(self.cam_params[i], self.cam_poses[i], image_sizes[i]))

    def get_group_measurement(self, targets, labels):
        z = []
        for node in self.cam_nodes:
            # Each camera gets its own copy to avoid cross-camera label contamination.
            z.append(node.get_measurement(targets, np.array(labels, copy=True)))
        return z
    
    def update_poses(self, poses):
        self.cam_poses = poses
        for i, pose in enumerate(poses):
            self.cam_nodes[i].update_pose(pose)
