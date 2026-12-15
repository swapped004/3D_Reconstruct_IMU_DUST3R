"""Other datasets, converted to EuRoC's folder layout ("ASL format") so the notebook runs on them unchanged.

    <out>/<seq>/mav0/cam0/data/<t_ns>.png + data.csv + sensor.yaml      (left camera)
                    /cam1/...                                            (right camera)
                    /imu0/data.csv + sensor.yaml                         (t, gyro xyz, acc xyz; body frame = IMU)
                    /state_groundtruth_estimate0/data.csv                (t, p, q wxyz, v, gyro bias, acc bias)

KITTI raw (Geiger et al., IJRR 2013): the rectified grayscale stereo pair (image_00 / image_01) from the
"sync" zip at 10 Hz, the 100 Hz OXTS IMU from the "extract" zip, and the OXTS GPS/INS solution as ground truth.
Only the needed folders are downloaded (HTTP range requests into the zips): about 0.6 GB instead of 11 GB.
The images are already rectified, so the camera files say "no distortion" and the notebook's rectification
step changes nothing.

Note: on KITTI the IMU and the ground truth come from the same OXTS unit (a high-grade INS), so the IMU there
is much better than EuRoC's.

PennCOSYVIO (Pfrommer et al., ICRA 2017): a hand-held rig walked from outdoors into a building (UPenn Singh
Center), about 150 m per sequence. Used: the VI-sensor's stereo pair (752x480, 20 Hz, global shutter) and its
200 Hz ADIS16488 IMU; ground truth from AprilTags (30 Hz, given for the rig = GoPro C2 frame).
Sequences: 'as', 'af' (path A, slow / fast), 'bs', 'bf' (path B). Only the chosen sequence's frames and imu.txt
are kept from the 10.5 GB visensor.tar ('as' is first in the tar: about 2.3 GB is read; the others need the
tar read up to them). The data server's HTTPS certificate does not verify, so certificate checks are turned
off for that one server (the files are images and text, not code).
"""
import io
import os
import shutil
import ssl
import urllib.request
import zipfile
import zlib

import numpy as np

KITTI_URL = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data'
OXTS_FIELDS = ('lat lon alt roll pitch yaw vn ve vf vl vu ax ay az af al au wx wy wz wf wl wu '
               'pos_accuracy vel_accuracy navstat numsats posmode velmode orimode').split()   # KITTI devkit order

# Settings that depend on the size of the scene (metres); merged into CFG after the settings cell.
# The method stays the same; only distances are scaled. EuRoC = the settings tuned on V1_01_easy.
PRESETS = {
    'euroc': {},
    'kitti': dict(
        min_depth=1.0, max_depth=60.0,
        fs_max_depth=25.0,          # FoundationStereo depth error grows with depth^2: about 0.5 m at 25 m (f*B = 380)
        icp_voxel=0.25, normal_radius=0.75, icp_max_corr=0.75, icp_tukey_k=0.25,
        icp_max_trans=0.75, icp_max_rot_deg=5.0,    # the car moves about 1 m per frame (10 Hz)
        submap_keyframes=10,
        map_voxel=0.10,
    ),
    'penncosyvio': dict(
        # walking at about 1 m/s (5 cm per frame at 20 Hz), large halls and an outdoor plaza: walls are farther
        # away than in EuRoC's rooms, so points up to 8 m are kept (f*B = 49 px m: depth error about 0.25 m at 8 m)
        max_depth=8.0, fs_max_depth=8.0,
        icp_voxel=0.08, normal_radius=0.25, icp_max_corr=0.25, icp_tukey_k=0.08,
        map_voxel=0.04,
    ),
}


def preset(dataset):
    return dict(PRESETS[dataset])


# ---------------------------------------------------------------- reading parts of a remote zip
class _RangeFile(io.RawIOBase):
    """A file on a web server that supports HTTP range requests, readable like a local file."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
            self.size = int(r.headers['Content-Length'])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read_range(self, start, end):
        """Bytes start .. end-1 in one request."""
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end - 1}'})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        assert len(data) == end - start, (len(data), end - start)
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        data = self.read_range(self.pos, self.pos + n)
        self.pos += n
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def fetch_zip_members(url, wanted, max_request=256 << 20):
    """Download only some members of a remote zip.

    wanted(name) -> local path to write the member to, or None to skip it.
    Members that sit next to each other in the zip are fetched together (one request per <= max_request bytes).
    Returns the number of files written."""
    rf = _RangeFile(url)
    infos = [(zi, wanted(zi.filename)) for zi in zipfile.ZipFile(rf).infolist() if not zi.is_dir()]
    infos = sorted([(zi, dst) for zi, dst in infos if dst], key=lambda x: x[0].header_offset)
    written, k = 0, 0
    while k < len(infos):
        start = infos[k][0].header_offset
        j = k
        while j + 1 < len(infos) and infos[j + 1][0].header_offset + infos[j + 1][0].compress_size + 1024 - start < max_request:
            j += 1
        last = infos[j][0]
        end = min(last.header_offset + 30 + len(last.filename.encode()) + 1024 + last.compress_size, rf.size)
        blob = rf.read_range(start, end)
        for zi, dst in infos[k:j + 1]:
            o = zi.header_offset - start
            assert blob[o:o + 4] == b'PK\x03\x04', zi.filename
            n_name, n_extra = int.from_bytes(blob[o + 26:o + 28], 'little'), int.from_bytes(blob[o + 28:o + 30], 'little')
            data = blob[o + 30 + n_name + n_extra:o + 30 + n_name + n_extra + zi.compress_size]
            if zi.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            else:
                assert zi.compress_type == zipfile.ZIP_STORED, zi.compress_type
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'wb') as f:
                f.write(data)
            written += 1
        print(f'  {written}/{len(infos)} files from {url.rsplit("/", 1)[-1]}')
        k = j + 1
    return written


# ---------------------------------------------------------------- KITTI raw -> ASL
def _kitti_times(path):
    """KITTI timestamps.txt ('2011-09-30 12:40:34.123456789' per line) -> int64 nanoseconds."""
    with open(path) as f:
        lines = [l.strip().replace(' ', 'T') for l in f if l.strip()]
    return np.array(lines, dtype='datetime64[ns]').astype(np.int64)


def _kitti_calib(path):
    out = {}
    with open(path) as f:
        for line in f:
            key, _, val = line.partition(':')
            try:
                out[key.strip()] = np.array(val.split(), dtype=float)
            except ValueError:
                pass                                  # calib_time
    return out


def _rt(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R).reshape(3, 3), np.asarray(t).reshape(3)
    return T


def _rot_xyz(roll, pitch, yaw):
    """OXTS orientation (KITTI devkit): R = Rz(yaw) Ry(pitch) Rx(roll), body -> world (x east, y north, z up)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _quat_wxyz(R):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()           # x y z w
    return np.concatenate([q[..., 3:], q[..., :3]], axis=-1)


def _write_yaml(path, d):
    import yaml
    with open(path, 'w') as f:
        yaml.safe_dump(d, f, default_flow_style=None, sort_keys=False)


def _T_BS(T):
    return {'cols': 4, 'rows': 4, 'data': [float(x) for x in np.asarray(T).reshape(-1)]}


def prepare_kitti(out_root, date='2011_09_30', drive='0027', tmp=None):
    """KITTI raw drive -> <out_root>/<date>_drive_<drive>/mav0 in EuRoC's layout. Returns the sequence name.
    Default = odometry sequence 07 (2011_09_30_drive_0027: 1,101 frames, 110 s, about 0.7 km, with a loop).
    Skips everything if the .complete marker exists."""
    seq = f'{date}_drive_{drive}'
    root = f'{out_root}/{seq}'
    if os.path.isfile(f'{root}/.complete'):
        return seq
    shutil.rmtree(root, ignore_errors=True)
    raw = tmp or f'{root}/_raw'
    os.makedirs(raw, exist_ok=True)
    sync = f'{KITTI_URL}/{seq}/{seq}_sync.zip'
    extract = f'{KITTI_URL}/{seq}/{seq}_extract.zip'

    # 1. download: calibration, the rectified grayscale pair + its timestamps, the 100 Hz OXTS packets
    with urllib.request.urlopen(f'{KITTI_URL}/{date}_calib.zip', timeout=120) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(raw)

    def want_sync(name):
        part = name.split(f'{seq}_sync/', 1)[-1]
        if part.startswith(('image_00/', 'image_01/')):
            return f'{raw}/sync/{part}'
        return None

    def want_extract(name):
        part = name.split(f'{seq}_extract/', 1)[-1]
        return f'{raw}/extract/{part}' if part.startswith('oxts/') else None

    print('KITTI: downloading the grayscale stereo pair (about 0.6 GB) and the 100 Hz OXTS data ...')
    fetch_zip_members(sync, want_sync)
    fetch_zip_members(extract, want_extract)

    # 2. calibration: rectified cam0 / cam1 pose in the IMU (body) frame
    cc = _kitti_calib(f'{raw}/{date}/calib_cam_to_cam.txt')
    iv = _kitti_calib(f'{raw}/{date}/calib_imu_to_velo.txt')
    vc = _kitti_calib(f'{raw}/{date}/calib_velo_to_cam.txt')
    T_velo_imu = _rt(iv['R'], iv['T'])                 # IMU -> velodyne
    T_cam0_velo = _rt(vc['R'], vc['T'])                # velodyne -> unrectified cam0
    R_rect = _rt(cc['R_rect_00'], np.zeros(3))         # unrectified cam0 -> rectified cam0
    T_rect0_imu = R_rect @ T_cam0_velo @ T_velo_imu
    P0, P1 = cc['P_rect_00'].reshape(3, 4), cc['P_rect_01'].reshape(3, 4)
    T_rect1_rect0 = _rt(np.eye(3), [P1[0, 3] / P1[0, 0], 0, 0])   # rectified cam1 = cam0 moved by the baseline
    T_B_c0 = np.linalg.inv(T_rect0_imu)
    T_B_c1 = T_B_c0 @ np.linalg.inv(T_rect1_rect0)
    W, H = (int(round(x)) for x in cc['S_rect_00'])
    print(f'  rectified {W}x{H}, f = {P0[0, 0]:.1f} px, baseline = {-P1[0, 3] / P1[0, 0]:.4f} m')

    # 3. cameras: images renamed to <t_ns>.png, data.csv, sensor.yaml
    t_cam = _kitti_times(f'{raw}/sync/image_00/timestamps.txt')
    mav0 = f'{root}/mav0'
    for cam, src, T in (('cam0', 'image_00', T_B_c0), ('cam1', 'image_01', T_B_c1)):
        os.makedirs(f'{mav0}/{cam}/data', exist_ok=True)
        files = sorted(os.listdir(f'{raw}/sync/{src}/data'))
        assert len(files) == len(t_cam), (cam, len(files), len(t_cam))
        for name, t in zip(files, t_cam):
            shutil.move(f'{raw}/sync/{src}/data/{name}', f'{mav0}/{cam}/data/{t}.png')
        with open(f'{mav0}/{cam}/data.csv', 'w') as f:
            f.write('#timestamp [ns],filename\n')
            f.writelines(f'{t},{t}.png\n' for t in t_cam)
        _write_yaml(f'{mav0}/{cam}/sensor.yaml', {
            'sensor_type': 'camera', 'comment': f'KITTI {seq} {src}, rectified (no distortion)',
            'T_BS': _T_BS(T), 'rate_hz': 10, 'resolution': [W, H], 'camera_model': 'pinhole',
            'intrinsics': [float(P0[0, 0]), float(P0[1, 1]), float(P0[0, 2]), float(P0[1, 2])],
            'distortion_model': 'radial-tangential', 'distortion_coefficients': [0.0, 0.0, 0.0, 0.0]})

    # 4. OXTS packets (100 Hz): IMU + ground truth
    col = {n: k for k, n in enumerate(OXTS_FIELDS)}   # (dataformat.txt itself has a typo: 'ay' twice, no 'az')
    t_ox = _kitti_times(f'{raw}/extract/oxts/timestamps.txt')
    pk = np.array([np.loadtxt(f'{raw}/extract/oxts/data/{k:010d}.txt') for k in range(len(t_ox))])
    assert pk.shape == (len(t_ox), len(OXTS_FIELDS)), pk.shape
    order = np.argsort(t_ox, kind='stable')
    t_ox, pk = t_ox[order], pk[order]
    keep = np.r_[True, np.diff(t_ox) > 0] & np.isfinite(pk).all(1)    # drop repeated / broken packets
    t_ox, pk = t_ox[keep], pk[keep]
    gyro = pk[:, [col['wx'], col['wy'], col['wz']]]
    acc = pk[:, [col['ax'], col['ay'], col['az']]]
    g_norm = np.median(np.linalg.norm(acc[:100], axis=1))
    print(f"  OXTS: {len(t_ox)} packets, {1e9 / np.median(np.diff(t_ox)):.1f} Hz, gaps over 20 ms: "
          f"{int((np.diff(t_ox) > 20e6).sum())}, |acc| in the first second {g_norm:.2f} m/s^2 (9.81 = includes gravity)")
    assert 8.5 < g_norm < 11.0, 'OXTS acceleration does not include gravity: the IMU convention needs checking'

    lat, lon, alt = (np.radians(pk[:, col['lat']]), np.radians(pk[:, col['lon']]), pk[:, col['alt']])
    er, scale = 6378137.0, np.cos(lat[0])               # Mercator, as in the KITTI devkit
    p = np.stack([scale * er * lon, scale * er * np.log(np.tan(np.pi / 4 + lat / 2)), alt], 1)
    p -= p[0]
    R = np.array([_rot_xyz(*pk[k, [col['roll'], col['pitch'], col['yaw']]]) for k in range(len(pk))])
    v = pk[:, [col['ve'], col['vn'], col['vu']]]        # world = x east, y north, z up

    os.makedirs(f'{mav0}/imu0', exist_ok=True)
    with open(f'{mav0}/imu0/data.csv', 'w') as f:
        f.write('#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],'
                'a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n')
        for t, w, a in zip(t_ox, gyro, acc):
            f.write(f'{t},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{a[0]:.9f},{a[1]:.9f},{a[2]:.9f}\n')
    _write_yaml(f'{mav0}/imu0/sensor.yaml', {
        'sensor_type': 'imu', 'comment': 'KITTI OXTS RT3003 (x forward, y left, z up); noise values: rough guesses',
        'T_BS': _T_BS(np.eye(4)), 'rate_hz': 100,
        'gyroscope_noise_density': 2.0e-4, 'gyroscope_random_walk': 2.0e-6,
        'accelerometer_noise_density': 2.0e-3, 'accelerometer_random_walk': 3.0e-4})

    q = _quat_wxyz(R)
    os.makedirs(f'{mav0}/state_groundtruth_estimate0', exist_ok=True)
    with open(f'{mav0}/state_groundtruth_estimate0/data.csv', 'w') as f:
        f.write('#timestamp,p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z [],'
                'v_RS_R_x [m s^-1],v_RS_R_y [m s^-1],v_RS_R_z [m s^-1],b_w_RS_S_x [rad s^-1],b_w_RS_S_y [rad s^-1],'
                'b_w_RS_S_z [rad s^-1],b_a_RS_S_x [m s^-2],b_a_RS_S_y [m s^-2],b_a_RS_S_z [m s^-2]\n')
        for k in range(len(t_ox)):
            f.write(f'{t_ox[k]},' + ','.join(f'{x:.9f}' for x in (*p[k], *q[k], *v[k])) + ',0,0,0,0,0,0\n')

    shutil.rmtree(raw, ignore_errors=True)
    open(f'{root}/.complete', 'w').close()
    print(f'KITTI {seq}: {len(t_cam)} stereo pairs, {(t_cam[-1] - t_cam[0]) * 1e-9:.1f} s -> {mav0}')
    return seq


# ---------------------------------------------------------------- PennCOSYVIO -> ASL
PCV_TAR = 'https://visiondata.cis.upenn.edu/penncosyvio/tarfiles/visensor.tar'
PCV_GT = 'https://raw.githubusercontent.com/daniilidis-group/penncosyvio/master/data/ground_truth/{seq}/pose.txt'
# Rig (B = GoPro C2) -> sensor transforms, X_sensor = T @ X_B (project page, "Extrinsic Calibration")
PCV_T_VL_B = _rt([[0.9991687124, -0.0059124048, -0.0403351908], [0.0050322682, 0.9997477793, -0.0218873038],
                  [0.0404544240, 0.0216661317, 0.9989464542]], [0.0427, -0.1168, -0.0199])     # VI-sensor left
PCV_T_VR_B = _rt([[0.9990911633, -0.0072415591, -0.0420048470], [0.0063429185, 0.9997489915, -0.0214877011],
                  [0.0421499079, 0.0212017389, 0.9988863156]], [-0.0675, -0.1165, -0.0201])    # VI-sensor right
PCV_T_VI_B = _rt([[0.9989551739, -0.0016800380, -0.0456698809], [0.0005817624, 0.9997105684, -0.0240508012],
                  [0.0456970689, 0.0239991032, 0.9986670221]], [-0.0310, -0.1257, -0.0171])    # VI-sensor IMU
# Stereo pair calibrated with Kalibr on the VI-sensor's own (badly) "rectified" images (project page: docs/
# visensor_calib.zip; reprojection error 0.07 px). The page warns that those images are not really rectified,
# so the notebook rectifies them again from this calibration.
PCV_CAM = {
    'cam0': dict(intrinsics=[447.3321154728993, 446.7974962565656, 369.83299466049243, 232.02962396301453],
                 dist=[-0.023385706472149614, 0.03204588277058991, -0.0022697832249421335, -0.0001550088611031938]),
    'cam1': dict(intrinsics=[446.6080062287467, 446.0068388934515, 376.65420813101184, 227.84963980023264],
                 dist=[-0.026557840906923848, 0.038436436548595264, -0.005898559078889569, 0.005034828402983613]),
}
PCV_T_C1_C0 = np.array([[0.9999988318965899, 7.458671263673241e-05, -0.001526644121034756, -0.11021788298358673],
                        [-6.87584013797899e-05, 0.9999927112465209, 0.0038174240148085804, 3.487588996714843e-05],
                        [0.0015269177228101167, -0.0038173145860533435, 0.9999915482800907, 0.0001773767670357794],
                        [0.0, 0.0, 0.0, 1.0]])


def _no_verify_ctx():
    """SSL context without certificate checks: only for the PennCOSYVIO server, whose certificate fails."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _stream_tar(url, handle, ctx=None, start=0, retries=5):
    """Read a remote (uncompressed) tar from start to end in one stream, without saving it.

    handle(name, size) -> True to receive the member's bytes, False to skip them, None to stop reading.
    Yields (name, bytes) for the members handle wanted. A dropped connection is resumed at the current member."""
    off = start
    while True:
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={off}-'})
            with urllib.request.urlopen(req, context=ctx, timeout=120) as r:
                long_name = None
                while True:
                    head = _read_exact(r, 512)
                    if head == bytes(512):
                        return                                    # end of archive
                    name = head[0:100].rstrip(b'\0').decode()
                    size = int(head[124:136].rstrip(b'\0 ') or b'0', 8)
                    kind = head[156:157]
                    prefix = head[345:500].rstrip(b'\0').decode() if head[257:262] == b'ustar' else ''
                    padded = (size + 511) // 512 * 512
                    if kind in (b'L', b'x'):                      # GNU long name / pax header for the next member
                        body = _read_exact(r, padded)[:size]
                        if kind == b'L':
                            long_name = body.rstrip(b'\0').decode()
                        else:
                            for line in body.decode().splitlines():
                                if ' path=' in line:
                                    long_name = line.split(' path=', 1)[1]
                        off += 512 + padded
                        continue
                    full = long_name or (f'{prefix}/{name}' if prefix else name)
                    long_name = None
                    want = handle(full, size) if kind in (b'0', b'\0') else False
                    if want is None:
                        return
                    if want:
                        data = _read_exact(r, padded)[:size]
                        yield full, data
                    else:
                        _skip(r, padded)
                    off += 512 + padded
        except (OSError, EOFError) as e:                          # includes timeouts and dropped connections
            retries -= 1
            if retries < 0:
                raise
            print(f'  connection problem ({e}); resuming at byte {off:,}')


def _read_exact(r, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = r.read(min(n - len(buf), 1 << 22))
        if not chunk:
            raise EOFError('stream ended early')
        buf += chunk
    return bytes(buf)


def _skip(r, n):
    while n > 0:
        chunk = r.read(min(n, 1 << 22))
        if not chunk:
            raise EOFError('stream ended early')
        n -= len(chunk)


def _gyro_bias_from_gt(t_imu, gyro, t_gt, R_wi):
    """Constant gyro bias = mean of (measured rate - ground-truth rate), both in the IMU frame.
    (EuRoC ships such a bias in its ground truth; PennCOSYVIO does not, so it is estimated the same way.)"""
    from scipy.spatial.transform import Rotation
    d = []
    for k in range(len(t_gt) - 1):
        m = (t_imu >= t_gt[k]) & (t_imu < t_gt[k + 1])
        if m.sum() < 3:
            continue
        w_gt = Rotation.from_matrix(R_wi[k].T @ R_wi[k + 1]).as_rotvec() / ((t_gt[k + 1] - t_gt[k]) * 1e-9)
        d.append(gyro[m].mean(0) - w_gt)
    return np.mean(d, axis=0)


def prepare_penncosyvio(out_root, seq='as', tmp=None):
    """PennCOSYVIO VI-sensor sequence -> <out_root>/<seq>/mav0 in EuRoC's layout. Returns the sequence name.
    Skips everything if the .complete marker exists."""
    import cv2
    assert seq in ('as', 'af', 'bs', 'bf'), seq
    root = f'{out_root}/{seq}'
    if os.path.isfile(f'{root}/.complete'):
        return seq
    shutil.rmtree(root, ignore_errors=True)
    raw = tmp or f'{root}/_raw'
    shutil.rmtree(raw, ignore_errors=True)
    os.makedirs(raw, exist_ok=True)
    mav0 = f'{root}/mav0'

    # 1. stream the tar once; keep this sequence's frames (re-saved as 1-channel PNG), timestamps and imu.txt
    top = f'visensor/{seq}/'
    folders = {'left_cam_frames': 'cam0', 'right_cam_frames': 'cam1'}
    seen, counts = [False], {'cam0': 0, 'cam1': 0}

    def handle(name, size):
        if not name.startswith(top):
            return None if seen[0] else False                    # the sequence's files are stored together
        seen[0] = True
        part = name[len(top):]
        return part == 'imu.txt' or part.split('/')[0] in folders and part.endswith(('.png', 'timestamps.txt'))

    print(f'PennCOSYVIO {seq}: reading visensor.tar (stereo frames + IMU; certificate checks off for this server) ...')
    for name, data in _stream_tar(PCV_TAR, handle, ctx=_no_verify_ctx()):
        part = name[len(top):]
        if part == 'imu.txt' or part.endswith('timestamps.txt'):
            dst = f'{raw}/{part}'
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'wb') as f:
                f.write(data)
            continue
        folder, fname = part.split('/')
        cam = folders[folder]
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)   # stored as 3 equal channels
        os.makedirs(f'{raw}/{cam}', exist_ok=True)
        cv2.imwrite(f'{raw}/{cam}/{fname}', img)
        counts[cam] += 1
        if sum(counts.values()) % 1000 == 0:
            print(f"  {counts['cam0']} left, {counts['cam1']} right frames")
    assert seen[0], f'{top} not found in the tar'

    # 2. cameras: frame_0001.png is the first line of timestamps.txt (seconds from the start of the sequence)
    t_left = np.loadtxt(f'{raw}/left_cam_frames/timestamps.txt')
    t_right = np.loadtxt(f'{raw}/right_cam_frames/timestamps.txt')
    n = min(len(t_left), counts['cam0'], counts['cam1'])
    print(f"  {counts['cam0']} left / {counts['cam1']} right frames, {len(t_left)} / {len(t_right)} timestamps -> {n} pairs")
    assert n > 0.95 * len(t_left), 'many frames are missing'
    assert np.allclose(t_left[:n], t_right[:n], atol=1e-3), 'left and right timestamps differ'
    t_cam = np.round(t_left[:n] * 1e9).astype(np.int64)
    T_I_B = PCV_T_VI_B                                          # rig -> IMU
    T_B_c0 = T_I_B @ np.linalg.inv(PCV_T_VL_B)                  # cam0 -> IMU (EuRoC: body frame = IMU)
    T_B_c1 = T_B_c0 @ np.linalg.inv(PCV_T_C1_C0)
    T_rig = PCV_T_VR_B @ np.linalg.inv(PCV_T_VL_B)
    print(f'  baseline: Kalibr {np.linalg.norm(PCV_T_C1_C0[:3, 3]):.4f} m, rig calibration '
          f'{np.linalg.norm(T_rig[:3, 3]):.4f} m (Kalibr is used for the stereo pair)')
    for cam, T in (('cam0', T_B_c0), ('cam1', T_B_c1)):
        os.makedirs(f'{mav0}/{cam}/data', exist_ok=True)
        for k, t in enumerate(t_cam):
            shutil.move(f'{raw}/{cam}/frame_{k + 1:04d}.png', f'{mav0}/{cam}/data/{t}.png')
        with open(f'{mav0}/{cam}/data.csv', 'w') as f:
            f.write('#timestamp [ns],filename\n')
            f.writelines(f'{t},{t}.png\n' for t in t_cam)
        _write_yaml(f'{mav0}/{cam}/sensor.yaml', {
            'sensor_type': 'camera', 'comment': f'PennCOSYVIO {seq} VI-sensor {"left" if cam == "cam0" else "right"} '
                                                '(Kalibr intrinsics; T_BS from the rig calibration)',
            'T_BS': _T_BS(T), 'rate_hz': 20, 'resolution': [752, 480], 'camera_model': 'pinhole',
            'intrinsics': PCV_CAM[cam]['intrinsics'],
            'distortion_model': 'radial-tangential', 'distortion_coefficients': PCV_CAM[cam]['dist']})

    # 3. IMU: imu.txt = t [s], acc xyz [m/s^2], gyro xyz [rad/s] -> EuRoC order (t [ns], gyro, acc)
    imu = np.loadtxt(f'{raw}/imu.txt')
    imu = imu[np.r_[True, np.diff(imu[:, 0]) > 0]]
    t_imu = np.round(imu[:, 0] * 1e9).astype(np.int64)
    acc, gyro = imu[:, 1:4], imu[:, 4:7]
    print(f'  IMU: {len(imu)} samples, {1e9 / np.median(np.diff(t_imu)):.0f} Hz, median |acc| '
          f'{np.median(np.linalg.norm(acc, axis=1)):.2f} m/s^2')
    os.makedirs(f'{mav0}/imu0', exist_ok=True)
    with open(f'{mav0}/imu0/data.csv', 'w') as f:
        f.write('#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],'
                'a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n')
        for t, w, a in zip(t_imu, gyro, acc):
            f.write(f'{t},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{a[0]:.9f},{a[1]:.9f},{a[2]:.9f}\n')
    _write_yaml(f'{mav0}/imu0/sensor.yaml', {
        'sensor_type': 'imu', 'comment': 'PennCOSYVIO VI-sensor ADIS16488; noise values: rough, from its datasheet',
        'T_BS': _T_BS(np.eye(4)), 'rate_hz': 200,
        'gyroscope_noise_density': 1.0e-4, 'gyroscope_random_walk': 2.0e-5,
        'accelerometer_noise_density': 1.0e-3, 'accelerometer_random_walk': 2.0e-4})

    # 4. ground truth (rig pose, 30 Hz, same clock) -> IMU pose; velocity by central differences
    with urllib.request.urlopen(PCV_GT.format(seq=seq), timeout=120) as r:
        gt = np.loadtxt(io.BytesIO(r.read()))
    t_gt = np.round(gt[:, 0] * 1e9).astype(np.int64)
    T_wb = np.tile(np.eye(4), (len(gt), 1, 1))
    T_wb[:, :3, :] = gt[:, 1:13].reshape(-1, 3, 4)
    T_wi = T_wb @ np.linalg.inv(T_I_B)
    p, R = T_wi[:, :3, 3], T_wi[:, :3, :3]
    v = np.gradient(p, t_gt * 1e-9, axis=0)
    bg = _gyro_bias_from_gt(t_imu, gyro, t_gt, R)
    print(f'  ground truth: {len(gt)} poses, path {np.linalg.norm(np.diff(p, axis=0), axis=1).sum():.1f} m | '
          f'gyro bias from ground truth {np.round(bg, 4)} rad/s ({np.degrees(np.linalg.norm(bg)):.2f} deg/s)')
    q = _quat_wxyz(R)
    os.makedirs(f'{mav0}/state_groundtruth_estimate0', exist_ok=True)
    with open(f'{mav0}/state_groundtruth_estimate0/data.csv', 'w') as f:
        f.write('#timestamp,p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],q_RS_y [],q_RS_z [],'
                'v_RS_R_x [m s^-1],v_RS_R_y [m s^-1],v_RS_R_z [m s^-1],b_w_RS_S_x [rad s^-1],b_w_RS_S_y [rad s^-1],'
                'b_w_RS_S_z [rad s^-1],b_a_RS_S_x [m s^-2],b_a_RS_S_y [m s^-2],b_a_RS_S_z [m s^-2]\n')
        for k in range(len(t_gt)):
            f.write(f'{t_gt[k]},' + ','.join(f'{x:.9f}' for x in (*p[k], *q[k], *v[k], *bg)) + ',0,0,0\n')

    shutil.rmtree(raw, ignore_errors=True)
    open(f'{root}/.complete', 'w').close()
    print(f'PennCOSYVIO {seq}: {n} stereo pairs, {(t_cam[-1] - t_cam[0]) * 1e-9:.1f} s -> {mav0}')
    return seq
