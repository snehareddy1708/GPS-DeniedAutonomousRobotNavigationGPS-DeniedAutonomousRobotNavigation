"""
=============================================================================
 REAL-WORLD ROBOT NAVIGATION  (NO GPS VERSION)
 OpenStreetMap  +  Auto-path simulation  +  RPLidar A1M8  +  A* / TangentBug
 + STATIC & DYNAMIC OBSTACLES
=============================================================================

 DEPENDENCIES:
   pip install opencv-python numpy osmnx shapely rplidar-roboticia

 HARDWARE:
   • RPLidar A1M8  → USB port  (set RPLIDAR_PORT below)
   • No GPS needed — robot auto-follows the A* planned path

 QUICK START:
   1. Set MAP_CENTER_LAT / MAP_CENTER_LON to your city area
   2. Set RPLIDAR_PORT to your serial port
   3. Run:  python robot_nav_osm_nogps.py
   4. Left-click  on map  → set new GOAL
   5. Right-click on map  → place a STATIC obstacle (circle)
   6. Press 'D'           → toggle Dynamic obstacles on/off
   7. Press 'C'           → clear all manually placed static obstacles
   8. Press ESC           → quit

 OBSTACLE LEGEND:
   ■ Dark-red filled circle  = static obstacle  (permanent until cleared)
   ● Magenta moving circle   = dynamic obstacle (simulated pedestrian/vehicle)
   Both types block A* planning AND the LiDAR simulation raycast.

 C-SPACE WINDOW:
   A separate window shows the Configuration Space (C-Space) — the inflated
   obstacle map used internally by A* for collision-free planning.
   • White  = free space  (robot centre can go here)
   • Black  = C-Space obstacle  (within robot_radius of any real obstacle)
   • Cyan   = A* explored nodes
   • Orange = planned path waypoints
   • Green  = goal marker
   • Blue   = robot position
   • Red    = dynamic obstacle centres
   • Yellow = static obstacle centres
   Press 'V' to toggle the C-Space window on/off.

=============================================================================
"""

import cv2
import numpy as np
import math
import heapq
import threading
import time
import random

# ── Optional imports ───────────────────────────────────────────────────────
try:
    import osmnx as ox
    OSM_AVAILABLE = True
except ImportError:
    OSM_AVAILABLE = False
    print("[OSM]   osmnx not found  →  pip install osmnx shapely")

try:
    from rplidar import RPLidar
    RPLIDAR_AVAILABLE = True
except ImportError:
    RPLIDAR_AVAILABLE = False
    print("[LiDAR] rplidar not found  →  pip install rplidar-roboticia")


# =============================================================================
#  CONFIG  — edit these before running
# =============================================================================

MAP_CENTER_LAT =  17.6868
MAP_CENTER_LON =  78.5600
MAP_RADIUS_M   =  400

RPLIDAR_PORT  = '/dev/ttyUSB0'
RPLIDAR_BAUD  = 115200
RPLIDAR_MIN_MM = 150

WIDTH, HEIGHT    = 960, 720
METERS_PER_PX    = (MAP_RADIUS_M * 2) / min(WIDTH, HEIGHT)

ROBOT_SPEED      = 2.5
robot_radius     = 12
grid_size        = 15
lookahead_steps  = 14
ALGORITHM        = "ASTAR"

lidar_range      = 110
lidar_rays       = 360
danger_threshold = 32
WORLD_SCALE      = lidar_range / (MAP_RADIUS_M * 1000 / min(WIDTH, HEIGHT))

AVOID_ROAD_TAGS = ["motorway","trunk","primary","secondary",
                   "tertiary","residential","living_street"]

# ── Static obstacle config ────────────────────────────────────────────────
STATIC_OBSTACLE_RADIUS = 18      # pixels — radius of right-click obstacles

# ── Dynamic obstacle config ───────────────────────────────────────────────
NUM_DYNAMIC_OBSTACLES  = 6       # how many simulated movers spawn
DYN_OBS_RADIUS         = 14      # pixels — radius of each dynamic obstacle
DYN_OBS_SPEED          = 1.2     # pixels per frame
DYN_OBSTACLES_ENABLED  = True    # toggle with 'D' key

# ── C-Space window config ─────────────────────────────────────────────────
CSPACE_WINDOW_NAME  = "C-Space (Configuration Space)"
CSPACE_SCALE        = 0.75       # display scale relative to main map size
CSPACE_ENABLED      = True       # toggle with 'V' key
CSPACE_UPDATE_EVERY = 5          # rebuild C-space image every N frames
                                 # (keeps it responsive without heavy CPU cost)


# =============================================================================
#  COORDINATE PROJECTOR
# =============================================================================
class GeoProjector:
    def __init__(self, center_lat, center_lon, meters_per_px, w, h):
        self.clat = math.radians(center_lat)
        self.clon = math.radians(center_lon)
        self.mpp  = meters_per_px
        self.cx   = w // 2
        self.cy   = h // 2
        self.R    = 6_371_000.0

    def latlon_to_px(self, lat, lon):
        dlat = math.radians(lat) - self.clat
        dlon = math.radians(lon) - self.clon
        dy   = -dlat * self.R
        dx   =  dlon * self.R * math.cos(self.clat)
        return int(self.cx + dx / self.mpp), int(self.cy + dy / self.mpp)

    def px_to_latlon(self, px, py):
        dx  = (px - self.cx) * self.mpp
        dy  = (py - self.cy) * self.mpp
        lat = math.degrees(self.clat + (-dy / self.R))
        lon = math.degrees(self.clon + (dx / (self.R * math.cos(self.clat))))
        return lat, lon


# =============================================================================
#  STATIC OBSTACLE MANAGER
# =============================================================================
class StaticObstacleManager:
    """
    Stores user-placed circular static obstacles.
    Right-click on the map to add one; press 'C' to clear all.
    These block A* grid cells and LiDAR simulation raycasts.
    """

    def __init__(self):
        self.obstacles = []   # list of (cx, cy, radius)

    def add(self, x, y, radius=STATIC_OBSTACLE_RADIUS):
        self.obstacles.append((x, y, radius))
        print(f"[Static] Added obstacle at ({x}, {y})  r={radius}px  "
              f"(total: {len(self.obstacles)})")

    def clear(self):
        n = len(self.obstacles)
        self.obstacles.clear()
        print(f"[Static] Cleared {n} obstacle(s).")

    def collides(self, px, py, clearance=0):
        """Return True if point (px,py) is within any obstacle + clearance."""
        for cx, cy, r in self.obstacles:
            if math.hypot(px - cx, py - cy) <= r + clearance:
                return True
        return False

    def draw(self, canvas):
        for cx, cy, r in self.obstacles:
            # Filled dark-red circle with white border
            cv2.circle(canvas, (cx, cy), r,       (30,  30, 120), -1)
            cv2.circle(canvas, (cx, cy), r,       (255, 255, 255),  1)
            cv2.circle(canvas, (cx, cy), r + 2,   (0,   0,  80),    1)
            cv2.putText(canvas, "S", (cx - 5, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)


# =============================================================================
#  DYNAMIC OBSTACLE MANAGER
# =============================================================================
class DynamicObstacleManager:
    """
    Simulates N moving obstacles (pedestrians / slow vehicles).
    Each obstacle wanders the free space, bouncing off OSM obstacles and
    the screen boundary.  They update every frame, causing the robot to
    replan when they enter its path.

    When real LiDAR is connected these are only drawn (the sensor sees them
    physically); in simulation mode they are injected into the LiDAR raycast.
    """

    def __init__(self, n=NUM_DYNAMIC_OBSTACLES, radius=DYN_OBS_RADIUS,
                 speed=DYN_OBS_SPEED):
        self.n      = n
        self.radius = radius
        self.speed  = speed
        self.obs    = []   # each entry: [x, y, vx, vy]
        self._spawn_all()

    # ── Spawn ──────────────────────────────────────────────────────────────
    def _spawn_all(self):
        self.obs = []
        attempts = 0
        while len(self.obs) < self.n and attempts < 2000:
            attempts += 1
            x = random.randint(self.radius + 5, WIDTH  - self.radius - 5)
            y = random.randint(self.radius + 5, HEIGHT - self.radius - 5)
            if collision_osm((x, y)):
                continue
            angle = random.uniform(0, 2 * math.pi)
            vx = self.speed * math.cos(angle)
            vy = self.speed * math.sin(angle)
            self.obs.append([float(x), float(y), vx, vy])
        print(f"[Dynamic] Spawned {len(self.obs)} dynamic obstacle(s).")

    # ── Update (call every frame) ──────────────────────────────────────────
    def update(self, static_mgr: StaticObstacleManager):
        """Move each dynamic obstacle; bounce on walls / OSM / static obs."""
        for o in self.obs:
            nx = o[0] + o[2]
            ny = o[1] + o[3]

            bounced = False
            # Boundary bounce
            if not (self.radius < nx < WIDTH  - self.radius): o[2] *= -1; bounced = True
            if not (self.radius < ny < HEIGHT - self.radius): o[3] *= -1; bounced = True
            if bounced:
                nx = o[0] + o[2]
                ny = o[1] + o[3]

            # OSM collision bounce
            if collision_osm((int(nx), int(ny))):
                o[2] *= -1
                o[3] *= -1
                nx = o[0] + o[2]
                ny = o[1] + o[3]
                # If still blocked, randomise direction
                if collision_osm((int(nx), int(ny))):
                    angle = random.uniform(0, 2 * math.pi)
                    o[2] = self.speed * math.cos(angle)
                    o[3] = self.speed * math.sin(angle)
                    nx, ny = o[0], o[1]

            # Static obstacle bounce
            if static_mgr.collides(int(nx), int(ny), clearance=self.radius):
                o[2] *= -1
                o[3] *= -1
                nx, ny = o[0], o[1]

            o[0], o[1] = nx, ny

            # Occasional random direction nudge so mover doesn't get stuck
            if random.random() < 0.008:
                angle = random.uniform(0, 2 * math.pi)
                o[2] = self.speed * math.cos(angle)
                o[3] = self.speed * math.sin(angle)

    def collides(self, px, py, clearance=0):
        """Return True if point is inside any dynamic obstacle + clearance."""
        if not DYN_OBSTACLES_ENABLED:
            return False
        for o in self.obs:
            if math.hypot(px - o[0], py - o[1]) <= self.radius + clearance:
                return True
        return False

    def draw(self, canvas):
        if not DYN_OBSTACLES_ENABLED:
            return
        for o in self.obs:
            cx, cy = int(o[0]), int(o[1])
            r = self.radius
            # Magenta filled with white ring
            cv2.circle(canvas, (cx, cy), r,     (200,  50, 200), -1)
            cv2.circle(canvas, (cx, cy), r,     (255, 255, 255),  1)
            cv2.circle(canvas, (cx, cy), r + 2, (100,   0, 100),  1)
            # Draw velocity arrow
            ex = int(cx + o[2] * 6)
            ey = int(cy + o[3] * 6)
            cv2.arrowedLine(canvas, (cx, cy), (ex, ey),
                            (255, 255, 255), 1, tipLength=0.5)
            cv2.putText(canvas, "D", (cx - 5, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

    def get_positions(self):
        """Return list of (x, y) centres for LiDAR injection."""
        return [(o[0], o[1]) for o in self.obs]


# =============================================================================
#  OSM MAP LOADER
# =============================================================================
class OSMMapLoader:
    def __init__(self, proj: GeoProjector, lat, lon, radius_m):
        self.proj           = proj
        self.lat            = lat
        self.lon            = lon
        self.radius         = radius_m
        self.obstacle_polys = []
        self.road_polys     = []
        self.map_image      = None

    def load(self):
        if not OSM_AVAILABLE:
            print("[OSM] Skipped — using blank map.")
            self.map_image = np.full((HEIGHT, WIDTH, 3), 230, np.uint8)
            return
        print(f"[OSM] Downloading  ({self.lat:.5f}, {self.lon:.5f})  "
              f"r={self.radius} m …")
        try:
            self._build()
            print(f"[OSM] Done — {len(self.obstacle_polys)} obstacles, "
                  f"{len(self.road_polys)} road polys")
        except Exception as e:
            print(f"[OSM] Failed: {e}  →  blank map used.")
            self.map_image = np.full((HEIGHT, WIDTH, 3), 230, np.uint8)

    def _build(self):
        pt     = (self.lat, self.lon)
        canvas = np.full((HEIGHT, WIDTH, 3), 242, np.uint8)

        try:
            G     = ox.graph_from_point(pt, dist=self.radius, network_type='drive')
            edges = ox.graph_to_gdfs(G, nodes=False)
            for _, row in edges.iterrows():
                hw   = row.get("highway", "")
                if isinstance(hw, list): hw = hw[0]
                geom = row.geometry
                if geom is None: continue
                coords = [self.proj.latlon_to_px(lat, lon) for lon, lat in geom.coords]
                pts = np.array(coords, np.int32)
                cv2.polylines(canvas, [pts], False, (90, 90, 90), 10)
                if hw in AVOID_ROAD_TAGS:
                    buf = self._buffer_line(coords, width=20)
                    if buf is not None:
                        self.road_polys.append(buf)
        except Exception as e:
            print(f"[OSM]   roads: {e}")

        try:
            Gw = ox.graph_from_point(pt, dist=self.radius, network_type='walk')
            ew = ox.graph_to_gdfs(Gw, nodes=False)
            for _, row in ew.iterrows():
                geom = row.geometry
                if geom is None: continue
                coords = [self.proj.latlon_to_px(lat, lon) for lon, lat in geom.coords]
                cv2.polylines(canvas, [np.array(coords, np.int32)], False, (170, 170, 170), 3)
        except Exception as e:
            print(f"[OSM]   sidewalks: {e}")

        try:
            gdf = ox.features_from_point(pt, tags={"building": True}, dist=self.radius)
            for _, row in gdf.iterrows():
                poly = self._geom_to_px(row.geometry)
                if poly is not None:
                    cv2.fillPoly(canvas,   [poly], (110, 105, 145))
                    cv2.polylines(canvas,  [poly], True, (70, 65, 110), 1)
                    self.obstacle_polys.append(poly)
        except Exception as e:
            print(f"[OSM]   buildings: {e}")

        try:
            gdf = ox.features_from_point(
                pt, tags={"natural": ["water","wetland"], "waterway": True},
                dist=self.radius)
            for _, row in gdf.iterrows():
                poly = self._geom_to_px(row.geometry)
                if poly is not None:
                    cv2.fillPoly(canvas, [poly], (180, 130, 70))
                    self.obstacle_polys.append(poly)
        except Exception as e:
            print(f"[OSM]   water: {e}")

        try:
            gdf = ox.features_from_point(
                pt, tags={"barrier": ["fence","wall","retaining_wall"]},
                dist=self.radius)
            for _, row in gdf.iterrows():
                geom = row.geometry
                if geom is None: continue
                if geom.geom_type in ("Polygon","MultiPolygon"):
                    poly = self._geom_to_px(geom)
                    if poly is not None:
                        cv2.polylines(canvas, [poly], True, (0, 80, 200), 2)
                        self.obstacle_polys.append(poly)
                elif geom.geom_type == "LineString":
                    coords = [self.proj.latlon_to_px(lat, lon) for lon, lat in geom.coords]
                    buf = self._buffer_line(coords, width=6)
                    if buf is not None:
                        cv2.polylines(canvas, [buf], True, (0, 80, 200), 1)
                        self.obstacle_polys.append(buf)
        except Exception as e:
            print(f"[OSM]   barriers: {e}")

        self._draw_compass(canvas)
        self._draw_scale(canvas)
        self.map_image = canvas

    def _geom_to_px(self, geom):
        if geom is None: return None
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        if geom.geom_type != "Polygon": return None
        coords = list(geom.exterior.coords)
        if len(coords) < 3: return None
        px = [self.proj.latlon_to_px(lat, lon) for lon, lat in coords]
        return np.array(px, np.int32)

    def _buffer_line(self, px_coords, width=12):
        if len(px_coords) < 2: return None
        half = width // 2
        left, right = [], []
        for i in range(len(px_coords) - 1):
            x1,y1 = px_coords[i];  x2,y2 = px_coords[i+1]
            dx,dy = x2-x1, y2-y1
            ln = math.hypot(dx, dy)
            if ln < 1: continue
            nx,ny = -dy/ln*half, dx/ln*half
            left  += [(int(x1+nx), int(y1+ny)), (int(x2+nx), int(y2+ny))]
            right += [(int(x1-nx), int(y1-ny)), (int(x2-nx), int(y2-ny))]
        pts = left + right[::-1]
        return np.array(pts, np.int32) if len(pts) >= 4 else None

    def _draw_compass(self, canvas):
        cx, cy, r = WIDTH-50, 50, 20
        cv2.circle(canvas, (cx,cy), r, (255,255,255), -1)
        cv2.circle(canvas, (cx,cy), r, (160,160,160),  1)
        cv2.arrowedLine(canvas,(cx,cy+r-4),(cx,cy-r+4),(0,0,180),2,tipLength=0.4)
        cv2.putText(canvas,"N",(cx-5,cy-r-4),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,180),1)

    def _draw_scale(self, canvas):
        bar_m  = 100
        bar_px = int(bar_m / METERS_PER_PX)
        x0, y0 = 20, HEIGHT - 22
        cv2.line(canvas,(x0,y0),(x0+bar_px,y0),(50,50,50),2)
        cv2.line(canvas,(x0,y0-4),(x0,y0+4),(50,50,50),2)
        cv2.line(canvas,(x0+bar_px,y0-4),(x0+bar_px,y0+4),(50,50,50),2)
        cv2.putText(canvas,f"{bar_m} m",(x0+bar_px+6,y0+4),
                    cv2.FONT_HERSHEY_SIMPLEX,0.38,(50,50,50),1)


# =============================================================================
#  RPLIDAR A1M8 MANAGER
# =============================================================================
class RPLidarManager:
    def __init__(self, port=RPLIDAR_PORT, baudrate=RPLIDAR_BAUD):
        self.port     = port
        self.baudrate = baudrate
        self.lidar    = None
        self.running  = False
        self._lock    = threading.Lock()
        self._angles    = np.linspace(0, 2*math.pi, lidar_rays, endpoint=False)
        self._distances = np.full(lidar_rays, float(lidar_range))
        self._thread    = None

    def start(self):
        if not RPLIDAR_AVAILABLE:
            print("[LiDAR] Library missing — simulation fallback.")
            return False
        try:
            self.lidar   = RPLidar(self.port, baudrate=self.baudrate)
            info         = self.lidar.get_info()
            health       = self.lidar.get_health()
            print(f"[LiDAR] Connected: {info}")
            print(f"[LiDAR] Health:    {health}")
            self.running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return True
        except Exception as e:
            print(f"[LiDAR] Failed: {e}  →  simulation fallback.")
            self.lidar = None
            return False

    def stop(self):
        self.running = False
        if self._thread: self._thread.join(timeout=2)
        if self.lidar:
            try:
                self.lidar.stop()
                self.lidar.stop_motor()
                self.lidar.disconnect()
                print("[LiDAR] Disconnected.")
            except: pass

    def _loop(self):
        try:
            for scan in self.lidar.iter_scans(max_buf_meas=500):
                if not self.running: break
                bucket = np.full(lidar_rays, float(lidar_range))
                for quality, angle_deg, dist_mm in scan:
                    if quality == 0 or dist_mm < RPLIDAR_MIN_MM: continue
                    dist_px = min(dist_mm * WORLD_SCALE, lidar_range)
                    idx     = int(angle_deg / 360.0 * lidar_rays) % lidar_rays
                    if dist_px < bucket[idx]:
                        bucket[idx] = dist_px
                smooth = bucket.copy()
                for i in range(lidar_rays):
                    smooth[i] = np.mean(bucket[[(i-1)%lidar_rays, i, (i+1)%lidar_rays]])
                with self._lock:
                    self._distances = smooth
        except Exception as e:
            print(f"[LiDAR] Scan error: {e}")
            self.running = False

    def get_scan(self):
        with self._lock:
            return self._angles.copy(), self._distances.copy()


# =============================================================================
#  GLOBAL OBSTACLE STATE
# =============================================================================
osm_obstacle_polys  = []
osm_road_polys      = []
lidar_mask          = np.zeros((HEIGHT, WIDTH), np.uint8)

static_obs_mgr  = StaticObstacleManager()
dynamic_obs_mgr = None   # instantiated after OSM loads so spawns avoid buildings


# =============================================================================
#  COLLISION  — OSM + Static + Dynamic + LiDAR mask
# =============================================================================

def collision_osm(point):
    """Pure OSM map collision (walls, roads)."""
    x, y = int(point[0]), int(point[1])
    if not (robot_radius <= x < WIDTH-robot_radius and
            robot_radius <= y < HEIGHT-robot_radius):
        return True
    for poly in osm_obstacle_polys:
        if cv2.pointPolygonTest(poly, (x, y), True) >= -robot_radius:
            return True
    for poly in osm_road_polys:
        if cv2.pointPolygonTest(poly, (x, y), True) >= -robot_radius:
            return True
    return False


def collision(point, t=0):
    """
    Full collision check:
      1. OSM map geometry
      2. Static user-placed obstacles
      3. Dynamic moving obstacles  (if enabled)
      4. Live LiDAR mask
    """
    x, y = int(point[0]), int(point[1])

    # --- OSM ---
    if collision_osm(point):
        return True

    # --- Static obstacles ---
    if static_obs_mgr.collides(x, y, clearance=robot_radius):
        return True

    # --- Dynamic obstacles ---
    if dynamic_obs_mgr is not None and DYN_OBSTACLES_ENABLED:
        if dynamic_obs_mgr.collides(x, y, clearance=robot_radius):
            return True

    # --- LiDAR mask (real sensor hits) ---
    if 0 <= y < HEIGHT and 0 <= x < WIDTH:
        if lidar_mask[y, x] > 0:
            return True

    return False


def update_lidar_mask(robot, angles, distances):
    """
    Paint real LiDAR hits into the mask.
    In simulation mode, also inject dynamic obstacle positions so the
    simulated raycast 'sees' them.
    """
    lidar_mask[:] = 0

    # Real / simulated ray hits
    for angle, dist in zip(angles, distances):
        if dist >= lidar_range - 2: continue
        hx = int(robot[0] + dist * math.cos(angle))
        hy = int(robot[1] + dist * math.sin(angle))
        if 0 <= hx < WIDTH and 0 <= hy < HEIGHT:
            cv2.circle(lidar_mask, (hx, hy), robot_radius, 255, -1)

    # Inject dynamic obstacles into mask (simulation only)
    if dynamic_obs_mgr is not None and DYN_OBSTACLES_ENABLED:
        for ox_, oy_ in dynamic_obs_mgr.get_positions():
            ox_, oy_ = int(ox_), int(oy_)
            if 0 <= ox_ < WIDTH and 0 <= oy_ < HEIGHT:
                cv2.circle(lidar_mask, (ox_, oy_),
                           dynamic_obs_mgr.radius + robot_radius, 255, -1)

    # Inject static obstacles into mask (so LiDAR 'sees' them too)
    for sx, sy, sr in static_obs_mgr.obstacles:
        cv2.circle(lidar_mask, (sx, sy), sr + robot_radius, 255, -1)


# =============================================================================
#  LIDAR — unified getter  (real A1M8 or simulation fallback)
# =============================================================================
def simulate_lidar(robot):
    """
    Raycast simulation that respects OSM geometry, static obstacles,
    and dynamic obstacles.
    """
    angles = np.linspace(0, 2*math.pi, lidar_rays, endpoint=False)
    dists  = []
    for angle in angles:
        hit = lidar_range
        for r in range(0, lidar_range, 3):
            x = int(robot[0] + r * math.cos(angle))
            y = int(robot[1] + r * math.sin(angle))
            if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                hit = r; break
            # OSM hit
            if collision_osm((x, y)):
                hit = r; break
            # Static obstacle hit
            if static_obs_mgr.collides(x, y, clearance=0):
                hit = r; break
            # Dynamic obstacle hit
            if (dynamic_obs_mgr is not None and DYN_OBSTACLES_ENABLED and
                    dynamic_obs_mgr.collides(x, y, clearance=0)):
                hit = r; break
        dists.append(hit)
    return angles, np.array(dists, float)


def get_lidar_scan(robot):
    if rplidar_mgr and rplidar_mgr.running:
        return rplidar_mgr.get_scan()
    return simulate_lidar(robot)


# =============================================================================
#  A* PLANNER
# =============================================================================
explored_nodes    = []
last_replan_point = None
mode              = "INIT"


def astar(start_pt, goal_pt):
    global explored_nodes
    explored_nodes = []
    sn = (int(start_pt[0]//grid_size), int(start_pt[1]//grid_size))
    gn = (int(goal_pt[0] //grid_size), int(goal_pt[1] //grid_size))
    open_list = []
    heapq.heappush(open_list, (0, sn))
    came = {}
    cost = {sn: 0}
    moves = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)]

    while open_list:
        _, cur = heapq.heappop(open_list)
        explored_nodes.append((cur[0]*grid_size, cur[1]*grid_size))
        if cur == gn:
            path = []
            while cur in came:
                path.append((cur[0]*grid_size, cur[1]*grid_size))
                cur = came[cur]
            path.reverse()
            return path
        for dx, dy in moves:
            nx, ny = cur[0]+dx, cur[1]+dy
            if 0 <= nx < WIDTH//grid_size and 0 <= ny < HEIGHT//grid_size:
                real = (nx*grid_size, ny*grid_size)
                if collision(real): continue
                nb = (nx, ny)
                nc = cost[cur] + math.hypot(dx, dy)
                if nb not in cost or nc < cost[nb]:
                    cost[nb] = nc
                    heapq.heappush(open_list,
                                   (nc + math.hypot(nx-gn[0], ny-gn[1]), nb))
                    came[nb] = cur
    return []


# =============================================================================
#  TANGENT BUG
# =============================================================================
class TangentBugPlanner:
    MTG = "MOTION_TO_GOAL"
    BF  = "BOUNDARY_FOLLOW"

    def __init__(self, goal_pt):
        self.goal       = goal_pt
        self.state      = self.MTG
        self.follow_dir = 1
        self.d_min      = float('inf')
        self.b_steps    = 0
        self.MAX_B      = 800
        self.step       = 4

    def _los(self, a, b):
        steps = int(math.hypot(b[0]-a[0], b[1]-a[1])/3)+1
        for i in range(steps+1):
            t = i/max(steps,1)
            if collision((int(a[0]+t*(b[0]-a[0])), int(a[1]+t*(b[1]-a[1])))): return False
        return True

    def _tangents(self, robot):
        angles = np.linspace(0, 2*math.pi, 72, endpoint=False)
        dists  = []
        for a in angles:
            hit = lidar_range
            for r in range(2, lidar_range, 2):
                x, y = int(robot[0]+r*math.cos(a)), int(robot[1]+r*math.sin(a))
                if not (0 <= x < WIDTH and 0 <= y < HEIGHT): hit = r; break
                if collision((x, y)): hit = r; break
            dists.append(hit)
        n = len(dists)
        return [(angles[i], dists[i]) for i in range(n)
                if abs(dists[i]-dists[(i-1)%n]) > 8]

    def step_robot(self, robot):
        global mode
        rp = (int(robot[0]), int(robot[1]))
        if self._los(rp, self.goal):
            self.state = self.MTG; self.d_min = float('inf')

        if self.state == self.MTG:
            mode = "TB_MOTION_TO_GOAL"
            dx = self.goal[0]-robot[0]
            dy = self.goal[1]-robot[1]
            dist = math.hypot(dx, dy)
            if dist < self.step: return list(robot)
            nx = robot[0] + dx/dist*self.step
            ny = robot[1] + dy/dist*self.step
            if not collision((nx, ny)):
                return [nx, ny]
            # blocked → switch to boundary follow
            self.state   = self.BF
            self.b_steps = 0
            self.d_min   = dist

        # BOUNDARY FOLLOW
        mode = "TB_BOUNDARY_FOLLOW"
        self.b_steps += 1
        if self.b_steps > self.MAX_B:
            return list(robot)

        tangents = self._tangents(robot)
        best_a, best_d = None, float('inf')
        for (a, d) in tangents:
            ex = robot[0] + d*math.cos(a)
            ey = robot[1] + d*math.sin(a)
            ed = math.hypot(self.goal[0]-ex, self.goal[1]-ey)
            if ed < best_d and self._los(rp, (ex, ey)):
                best_d = ed; best_a = a

        if best_a is not None and best_d < self.d_min:
            self.d_min = best_d
            nx = robot[0] + self.step*math.cos(best_a)
            ny = robot[1] + self.step*math.sin(best_a)
            if not collision((nx, ny)):
                return [nx, ny]

        # Sweep boundary
        base_a = math.atan2(self.goal[1]-robot[1], self.goal[0]-robot[0])
        for da in np.linspace(0, 2*math.pi, 36, endpoint=False):
            a = base_a + self.follow_dir*da
            nx = robot[0] + self.step*math.cos(a)
            ny = robot[1] + self.step*math.sin(a)
            if not collision((nx, ny)):
                return [nx, ny]
        return list(robot)


# =============================================================================
#  REPLAN LOGIC  (shared between A* and TangentBug)
# =============================================================================
tangent_bug       = None
current_path      = []
path_index        = 0
dynamic_replan_cd = 0   # cooldown counter to avoid replanning every frame


def replan(robot, goal):
    """Replan full path using chosen algorithm."""
    global current_path, path_index, tangent_bug, mode
    if ALGORITHM == "TANGENTBUG":
        tangent_bug = TangentBugPlanner(goal)
        current_path = []
        path_index   = 0
        mode         = "TANGENTBUG"
    else:
        current_path = astar(robot, goal)
        path_index   = 0
        mode         = "ASTAR"
    print(f"[Nav] Replanned  algo={ALGORITHM}  path_len={len(current_path)}")


def should_replan_dynamic(robot, goal):
    """
    Return True if a dynamic obstacle has entered the current planned path
    within lookahead_steps, warranting a replan.
    """
    if dynamic_obs_mgr is None or not DYN_OBSTACLES_ENABLED:
        return False
    check_path = current_path[path_index:path_index + lookahead_steps]
    for wp in check_path:
        if dynamic_obs_mgr.collides(wp[0], wp[1], clearance=robot_radius + 4):
            return True
    return False


# =============================================================================
#  DRAW HELPERS
# =============================================================================

def draw_lidar(canvas, robot, angles, distances):
    overlay = canvas.copy()
    robot_i  = (int(robot[0]), int(robot[1]))
    danger   = False

    for angle, dist in zip(angles, distances):
        end_x = int(robot[0] + dist * math.cos(angle))
        end_y = int(robot[1] + dist * math.sin(angle))
        color = (0, 80, 255) if dist < danger_threshold else (0, 200, 100)
        cv2.line(overlay, robot_i, (end_x, end_y), color, 1)
        if dist < danger_threshold:
            danger = True

    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
    cv2.circle(canvas, robot_i, lidar_range, (0, 200, 100), 1)
    return danger


def draw_path(canvas):
    if not current_path: return
    for i in range(path_index, min(len(current_path)-1, path_index+lookahead_steps)):
        cv2.line(canvas, current_path[i], current_path[i+1], (255, 150, 0), 2)
    for pt in current_path[path_index::3]:
        cv2.circle(canvas, pt, 2, (255, 200, 100), -1)


def draw_explored(canvas):
    for pt in explored_nodes[-300:]:
        cv2.circle(canvas, pt, 2, (180, 220, 255), -1)


def draw_hud(canvas, robot, goal, danger, frame_count):
    dist_to_goal = math.hypot(goal[0]-robot[0], goal[1]-robot[1]) * METERS_PER_PX
    dyn_status   = "ON" if DYN_OBSTACLES_ENABLED else "OFF"
    csp_status   = "ON" if CSPACE_ENABLED else "OFF"
    lines = [
        f"Mode : {mode}",
        f"Algo : {ALGORITHM}",
        f"Goal : {dist_to_goal:.1f} m",
        f"Path : {len(current_path)-path_index} wps",
        f"DANGER: {'YES' if danger else 'no'}",
        f"StaticObs : {len(static_obs_mgr.obstacles)}",
        f"DynObs [{dyn_status}]: {len(dynamic_obs_mgr.obs) if dynamic_obs_mgr else 0}",
        f"C-Space [{csp_status}]: V",
        f"Frame: {frame_count}",
    ]
    bx, by = 10, 18
    for i, line in enumerate(lines):
        col = (0, 0, 220) if "DANGER: YES" in line else (30, 30, 30)
        cv2.putText(canvas, line, (bx, by + i*17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

    # Legend
    lx, ly = WIDTH - 210, HEIGHT - 128
    cv2.rectangle(canvas, (lx-5, ly-14), (WIDTH-5, HEIGHT-5), (255,255,255), -1)
    cv2.rectangle(canvas, (lx-5, ly-14), (WIDTH-5, HEIGHT-5), (180,180,180),  1)
    legend = [
        ("Left-click : set goal",       (30,30,30)),
        ("Right-click: static obstacle",(30,30,120)),
        ("D : toggle dynamic obs",      (150,0,150)),
        ("C : clear static obs",        (30,30,30)),
        ("V : toggle C-Space window",   (0,120,120)),
        ("ESC : quit",                  (30,30,30)),
    ]
    for i, (txt, col) in enumerate(legend):
        cv2.putText(canvas, txt, (lx, ly + i*18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)


# =============================================================================
#  C-SPACE WINDOW
# =============================================================================

class CSpaceVisualizer:
    """
    Builds and displays the Configuration Space (C-Space) map used by A*.

    The C-Space is a binary occupancy grid where every cell that would cause
    the robot centre to collide (accounting for robot_radius inflation) is
    marked as occupied.  The A* planner queries this same collision() function,
    so the C-Space window shows exactly the search space A* sees.

    Layers drawn (bottom → top):
      1. White background = free C-Space
      2. Black cells      = inflated obstacles (OSM + static + dynamic + LiDAR)
      3. Faint grid lines = A* grid cells
      4. Cyan dots        = A* explored nodes (last 300)
      5. Orange line+dots = planned path
      6. Yellow circles   = static obstacle centres
      7. Red circles      = dynamic obstacle centres
      8. Green cross      = goal
      9. Blue filled      = robot position
     10. Legend / HUD     = top-left overlay
    """

    # Grid cell size for the C-space bitmap (same as A* grid_size)
    CELL = grid_size

    def __init__(self):
        self.cw = int(WIDTH  * CSPACE_SCALE)
        self.ch = int(HEIGHT * CSPACE_SCALE)
        self._last_img  = None          # cached C-Space base image
        self._cache_age = CSPACE_UPDATE_EVERY  # force rebuild on first frame

    # ── helpers ──────────────────────────────────────────────────────────
    def _scale_pt(self, pt):
        """Scale a main-map pixel point to C-Space display coordinates."""
        return (int(pt[0] * CSPACE_SCALE), int(pt[1] * CSPACE_SCALE))

    # ── build occupancy base ──────────────────────────────────────────────
    def _build_base(self):
        """
        Rasterise the C-Space occupancy grid.
        Each A* grid cell centre is tested with collision(); blocked cells are
        painted black, free cells white.  This matches exactly what A* sees.
        Returns a BGR image at full (WIDTH x HEIGHT) resolution (scaled later).
        """
        base = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)  # start all-white

        cols = WIDTH  // self.CELL
        rows = HEIGHT // self.CELL

        for gy in range(rows):
            for gx in range(cols):
                cx = gx * self.CELL + self.CELL // 2
                cy = gy * self.CELL + self.CELL // 2
                if collision((cx, cy)):
                    # Blocked cell → fill black
                    x0 = gx * self.CELL
                    y0 = gy * self.CELL
                    cv2.rectangle(base,
                                  (x0, y0),
                                  (x0 + self.CELL - 1, y0 + self.CELL - 1),
                                  (20, 20, 20), -1)

        return base

    # ── draw grid overlay ─────────────────────────────────────────────────
    def _draw_grid(self, img):
        """Draw faint grid lines matching the A* cell size."""
        grid_color = (200, 200, 200)
        for gx in range(0, WIDTH, self.CELL):
            cv2.line(img, (gx, 0), (gx, HEIGHT), grid_color, 1)
        for gy in range(0, HEIGHT, self.CELL):
            cv2.line(img, (0, gy), (WIDTH, gy), grid_color, 1)

    # ── main update / render ──────────────────────────────────────────────
    def update(self, robot, goal_pt, frame_count):
        """
        Rebuild (if due) and display the C-Space window.
        Called once per main loop iteration.
        """
        if not CSPACE_ENABLED:
            # If just toggled off, destroy the window cleanly
            try:
                cv2.destroyWindow(CSPACE_WINDOW_NAME)
            except Exception:
                pass
            return

        # ── Rebuild occupancy base on schedule ───────────────────────────
        self._cache_age += 1
        if self._cache_age >= CSPACE_UPDATE_EVERY or self._last_img is None:
            self._cache_age = 0
            self._last_img  = self._build_base()
            self._draw_grid(self._last_img)

        # ── Composite dynamic layers onto a fresh copy ────────────────────
        img = self._last_img.copy()

        # A* explored nodes (cyan)
        for pt in explored_nodes[-300:]:
            sp = self._scale_pt(pt)
            # draw directly at full res before scaling
            cv2.circle(img, pt, max(2, self.CELL // 4), (200, 230, 50), -1)

        # Planned path (orange)
        if current_path and path_index < len(current_path):
            pts_ahead = current_path[path_index:]
            for i in range(len(pts_ahead) - 1):
                cv2.line(img, pts_ahead[i], pts_ahead[i+1], (0, 140, 255), 2)
            for pt in pts_ahead[::2]:
                cv2.circle(img, pt, 3, (0, 180, 255), -1)

        # Static obstacle centres (yellow)
        for sx, sy, sr in static_obs_mgr.obstacles:
            cv2.circle(img, (sx, sy), sr,     (0, 220, 220), 2)
            cv2.circle(img, (sx, sy), 4,      (0, 220, 220), -1)
            cv2.putText(img, "S", (sx - 5, sy - sr - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 180, 180), 1)

        # Dynamic obstacle centres (red) — if enabled
        if dynamic_obs_mgr is not None and DYN_OBSTACLES_ENABLED:
            for ox_, oy_ in dynamic_obs_mgr.get_positions():
                ox_, oy_ = int(ox_), int(oy_)
                r = dynamic_obs_mgr.radius
                cv2.circle(img, (ox_, oy_), r,  (50,  50, 220), 2)
                cv2.circle(img, (ox_, oy_), 4,  (50,  50, 220), -1)
                cv2.putText(img, "D", (ox_ - 5, oy_ - r - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (50, 50, 200), 1)

        # Goal marker (green cross)
        gx, gy = int(goal_pt[0]), int(goal_pt[1])
        cv2.drawMarker(img, (gx, gy), (0, 200, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.circle(img, (gx, gy), robot_radius, (0, 180, 0), 1)

        # Robot position (blue)
        ri = (int(robot[0]), int(robot[1]))
        cv2.circle(img, ri, robot_radius,     (220, 60, 20), -1)
        cv2.circle(img, ri, robot_radius + 2, (255, 255, 255), 1)

        # Robot inflation radius ring (dashed look via arc)
        cv2.circle(img, ri, robot_radius, (255, 200, 100), 1)

        # ── Legend ────────────────────────────────────────────────────────
        legend_items = [
            ((20, 20, 20),   "Blocked C-Space"),
            ((200, 230, 50), "A* explored"),
            ((0, 140, 255),  "Planned path"),
            ((0, 220, 220),  "Static obs centre"),
            ((50, 50, 220),  "Dynamic obs centre"),
            ((0, 200, 0),    "Goal"),
            ((220, 60, 20),  "Robot"),
        ]
        lx, ly = 8, 12
        box_h = len(legend_items) * 16 + 8
        cv2.rectangle(img, (lx - 4, ly - 10),
                      (lx + 165, ly + box_h), (255, 255, 255), -1)
        cv2.rectangle(img, (lx - 4, ly - 10),
                      (lx + 165, ly + box_h), (180, 180, 180),  1)
        for i, (col, label) in enumerate(legend_items):
            y = ly + i * 16
            cv2.rectangle(img, (lx, y), (lx + 12, y + 10), col, -1)
            cv2.putText(img, label, (lx + 16, y + 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (30, 30, 30), 1)

        # Title bar
        title_y = ly + box_h + 14
        cv2.putText(img,
                    f"C-Space  |  grid={grid_size}px  robot_r={robot_radius}px  "
                    f"scale={CSPACE_SCALE}x",
                    (8, title_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (60, 60, 60), 1)

        # ── Scale and show ─────────────────────────────────────────────────
        display = cv2.resize(img, (self.cw, self.ch),
                             interpolation=cv2.INTER_NEAREST)
        cv2.imshow(CSPACE_WINDOW_NAME, display)


# =============================================================================
#  MOUSE CALLBACK
# =============================================================================
goal   = [WIDTH // 2 + 80, HEIGHT // 2 - 60]
_needs_replan = False


def on_mouse(event, x, y, flags, param):
    global goal, _needs_replan
    if event == cv2.EVENT_LBUTTONDOWN:
        if not collision_osm((x, y)):
            goal = [x, y]
            _needs_replan = True
            print(f"[Nav] New goal: ({x}, {y})")
        else:
            print(f"[Nav] Goal ({x},{y}) is inside an obstacle — ignored.")
    elif event == cv2.EVENT_RBUTTONDOWN:
        static_obs_mgr.add(x, y)
        _needs_replan = True   # replan since new obstacle may block current path


# =============================================================================
#  MAIN LOOP
# =============================================================================

def main():
    global osm_obstacle_polys, osm_road_polys
    global rplidar_mgr, dynamic_obs_mgr
    global current_path, path_index, mode
    global _needs_replan, goal, dynamic_replan_cd
    global DYN_OBSTACLES_ENABLED, CSPACE_ENABLED

    proj   = GeoProjector(MAP_CENTER_LAT, MAP_CENTER_LON, METERS_PER_PX, WIDTH, HEIGHT)
    loader = OSMMapLoader(proj, MAP_CENTER_LAT, MAP_CENTER_LON, MAP_RADIUS_M)
    loader.load()

    osm_obstacle_polys = loader.obstacle_polys
    osm_road_polys     = loader.road_polys
    base_map           = loader.map_image

    # ── LiDAR ────────────────────────────────────────────────────────────
    rplidar_mgr = RPLidarManager()
    rplidar_mgr.start()

    # ── Dynamic obstacles (spawned after OSM so they avoid buildings) ──
    dynamic_obs_mgr = DynamicObstacleManager()

    # ── C-Space visualizer ────────────────────────────────────────────
    cspace_viz = CSpaceVisualizer()

    # ── Robot initial position ────────────────────────────────────────
    robot = [float(WIDTH // 2), float(HEIGHT // 2)]

    # ── Window & mouse ────────────────────────────────────────────────
    cv2.namedWindow("Robot Nav")
    cv2.setMouseCallback("Robot Nav", on_mouse)

    # ── Initial plan ─────────────────────────────────────────────────
    replan(robot, goal)
    frame_count = 0

    print("\n[Nav] Controls:")
    print("  Left-click  → new goal")
    print("  Right-click → place static obstacle")
    print("  D           → toggle dynamic obstacles")
    print("  C           → clear static obstacles")
    print("  V           → toggle C-Space window")
    print("  ESC         → quit\n")

    while True:
        frame_count += 1
        canvas = base_map.copy()

        # ── Handle replan request (goal / new static obs) ─────────────
        if _needs_replan:
            replan(robot, goal)
            _needs_replan = False
            dynamic_replan_cd = 0

        # ── LiDAR ─────────────────────────────────────────────────────
        angles, distances = get_lidar_scan(robot)
        update_lidar_mask(robot, angles, distances)

        # ── Dynamic obstacle update ────────────────────────────────────
        dynamic_obs_mgr.update(static_obs_mgr)

        # ── Reactive replan if dynamic obstacle blocks path ────────────
        dynamic_replan_cd -= 1
        if dynamic_replan_cd <= 0 and should_replan_dynamic(robot, goal):
            print("[Nav] Dynamic obstacle on path — replanning …")
            replan(robot, goal)
            dynamic_replan_cd = 20   # 20-frame cooldown to avoid thrashing

        # ── Move robot ────────────────────────────────────────────────
        if ALGORITHM == "TANGENTBUG" and tangent_bug:
            new_pos = tangent_bug.step_robot(robot)
            robot   = new_pos
        elif current_path and path_index < len(current_path):
            target  = current_path[path_index]
            dx = target[0] - robot[0]
            dy = target[1] - robot[1]
            dist = math.hypot(dx, dy)
            if dist < ROBOT_SPEED:
                path_index += 1
            else:
                nx = robot[0] + dx/dist * ROBOT_SPEED
                ny = robot[1] + dy/dist * ROBOT_SPEED
                # Local dynamic-avoidance: nudge robot if next step collides
                if collision((nx, ny)):
                    blocked = True
                    for steer in np.linspace(0.2, math.pi, 10):
                        for sign in (1, -1):
                            a  = math.atan2(dy, dx) + sign * steer
                            nx2 = robot[0] + math.cos(a) * ROBOT_SPEED
                            ny2 = robot[1] + math.sin(a) * ROBOT_SPEED
                            if not collision((nx2, ny2)):
                                nx, ny = nx2, ny2
                                blocked = False
                                break
                        if not blocked: break
                    if not blocked:
                        robot = [nx, ny]
                else:
                    robot = [nx, ny]

        # ── Draw layers ───────────────────────────────────────────────
        draw_explored(canvas)
        draw_path(canvas)

        # LiDAR overlay
        danger = draw_lidar(canvas, robot, angles, distances)

        # Static obstacles
        static_obs_mgr.draw(canvas)

        # Dynamic obstacles
        dynamic_obs_mgr.draw(canvas)

        # Goal marker
        gx, gy = int(goal[0]), int(goal[1])
        cv2.drawMarker(canvas, (gx, gy), (0, 255, 0),
                       cv2.MARKER_CROSS, 20, 2)
        cv2.circle(canvas, (gx, gy), robot_radius, (0, 200, 0), 1)

        # Robot
        ri = (int(robot[0]), int(robot[1]))
        cv2.circle(canvas, ri, robot_radius,     (0, 0, 255), -1)
        cv2.circle(canvas, ri, robot_radius + 2, (255, 255, 255), 1)

        # HUD
        draw_hud(canvas, robot, goal, danger, frame_count)

        cv2.imshow("Robot Nav", canvas)

        # ── C-Space window update ─────────────────────────────────────
        cspace_viz.update(robot, goal, frame_count)

        # ── Key handling ──────────────────────────────────────────────
        key = cv2.waitKey(30) & 0xFF
        if key == 27:   # ESC
            break
        elif key == ord('d') or key == ord('D'):
            DYN_OBSTACLES_ENABLED = not DYN_OBSTACLES_ENABLED
            status = "ENABLED" if DYN_OBSTACLES_ENABLED else "DISABLED"
            print(f"[Dynamic] Dynamic obstacles {status}.")
            replan(robot, goal)
        elif key == ord('c') or key == ord('C'):
            static_obs_mgr.clear()
            replan(robot, goal)
        elif key == ord('r') or key == ord('R'):
            print("[Nav] Manual replan triggered.")
            replan(robot, goal)
        elif key == ord('v') or key == ord('V'):
            CSPACE_ENABLED = not CSPACE_ENABLED
            status = "ENABLED" if CSPACE_ENABLED else "DISABLED"
            print(f"[C-Space] Window {status}.")
            if not CSPACE_ENABLED:
                try:
                    cv2.destroyWindow(CSPACE_WINDOW_NAME)
                except Exception:
                    pass

    # ── Cleanup ───────────────────────────────────────────────────────
    rplidar_mgr.stop()
    cv2.destroyAllWindows()
    print("[Nav] Exited.")


# =============================================================================
#  ENTRY POINT
# =============================================================================
rplidar_mgr = None

if __name__ == "__main__":
    main()