"""Mission-level state machine: takeoff, explore, goto, orbit, return, land."""
import time
import numpy as np

import config as C
import exploration as EX
import planning as PL
from mapping import OccupancyGrid
from safety import SafetyFilter

LANDED, TAKEOFF, HOVER, EXPLORE, GOTO, ORBIT, RETURN, LANDING = (
    "LANDED", "TAKEOFF", "HOVER", "EXPLORE", "GOTO", "ORBIT", "RETURN", "LANDING")


class Autopilot:
    def __init__(self, drone, grid: OccupancyGrid):
        self.drone = drone
        self.grid = grid
        self.follower = PL.WaypointFollower()
        self.safety = SafetyFilter(grid)
        self.state = LANDED
        self.cruise_alt = C.CRUISE_ALTITUDE
        self.hold = np.array([0.0, 0.0, 0.0])
        self.yaw_sp = 0.0
        self.goal_world = None
        self.path_world = None
        self.blacklist = {}
        self.orbit_center = np.array([0.0, 0.0])
        self.orbit_radius = 5.0
        self.orbit_angle = 0.0
        self.explore_done = False
        self.last_plan_t = 0.0
        self.scan_yaw = 0.0
        self.messages = []
        self.after_return = None
        self.tick = 0
        self._stall_ref = np.zeros(3)
        self._stall_ticks = 0
        self.base_alt = C.CRUISE_ALTITUDE
        self.guard_events = 0
        self._last_guard_log = -10**6
        self._guard_was_on = False
        self._bootstrap_ticks = 0

    # ------------------------------------------------------------------ utils
    def log(self, msg):
        self.messages.append(msg)
        print(f"[drone] {msg}")

    def pos(self):
        return self.drone.state()["pos"]

    def context(self):
        p = self.pos()
        s = self.grid.stats()
        return (f"position=({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) "
                f"state={self.state} map_explored={s['explored_pct']:.0f}%")

    # -------------------------------------------------------------- commands
    def handle(self, cmd):
        a = cmd.action
        if cmd.say:
            self.log(cmd.say)

        if a == "takeoff":
            self.state = TAKEOFF
            p = self.pos()
            self.hold = np.array([p[0], p[1], self.cruise_alt])
        elif a == "land":
            self.state = LANDING
            self.follower.set_path(None)
        elif a == "stop":
            p = self.pos()
            self.hold = np.array([p[0], p[1], max(p[2], 0.5)])
            self.follower.set_path(None)
            self.state = HOVER if p[2] > 0.4 else LANDED
        elif a == "explore":
            self._ensure_airborne()
            self.explore_done = False
            self.blacklist.clear()
            self.follower.set_path(None)
            self.state = EXPLORE
        elif a == "goto":
            self._ensure_airborne()
            x = float(cmd.args.get("x", self.pos()[0]))
            y = float(cmd.args.get("y", self.pos()[1]))
            z = float(cmd.args.get("z", self.cruise_alt))
            self.cruise_alt = z
            self.base_alt = z
            self.goal_world = np.array([x, y, z])
            self.follower.set_path(None)
            self.state = GOTO
        elif a == "orbit":
            self._ensure_airborne()
            r = float(cmd.args.get("radius", 5.0))
            p = self.pos()
            cx = float(cmd.args.get("x", p[0]))
            cy = float(cmd.args.get("y", p[1]))
            self.orbit_center = np.array([cx, cy])
            self.orbit_radius = max(1.5, r)
            self.orbit_angle = np.arctan2(p[1] - cy, p[0] - cx)
            self.state = ORBIT
        elif a == "return_home":
            self._ensure_airborne()
            self.goal_world = np.array([C.HOME[0], C.HOME[1], self.cruise_alt])
            self.follower.set_path(None)
            self.state = RETURN
        elif a == "set_altitude":
            self.cruise_alt = float(np.clip(cmd.args.get("z", C.CRUISE_ALTITUDE), 0.6, 12.0))
            self.base_alt = self.cruise_alt
            self.hold[2] = self.cruise_alt
            if self.follower.path is not None:
                self.follower.path[:, 2] = self.cruise_alt
            if self.goal_world is not None:
                self.goal_world[2] = self.cruise_alt
        elif a == "status":
            p = self.pos()
            s = self.grid.stats()
            self.log(f"state={self.state} pos=({p[0]:.1f},{p[1]:.1f},{p[2]:.1f}) "
                     f"map {s['explored_pct']:.1f}% explored "
                     f"({s['free']} free / {s['occupied']} occupied cells)")

    def _ensure_airborne(self):
        if self.state == LANDED or self.pos()[2] < 0.5:
            p = self.pos()
            self.hold = np.array([p[0], p[1], self.cruise_alt])
            self.state = TAKEOFF

    # --------------------------------------------------------------- planning
    def _blocked_and_unknown(self):
        blocked = self.grid.inflated_obstacles()
        cls = self.grid.classified()
        unknown = (cls == 0)
        return blocked, unknown

    def _plan_to(self, goal_xy, blocked, unknown):
        start = tuple(self.grid.world_to_cell(self.pos()[:2])[0])
        goal = tuple(self.grid.world_to_cell(np.asarray(goal_xy))[0])
        cells = PL.astar(blocked, unknown, start, goal)
        if not cells:
            return None
        cells = PL.shortcut(cells, blocked)
        return PL.path_to_world(self.grid, cells, self.cruise_alt)

    def _next_frontier(self, blocked, unknown):
        cls = self.grid.classified()
        mask = EX.find_frontier_cells(cls)
        clusters = EX.cluster(mask)
        if not clusters:
            return None, None
        robot_cell = self.grid.world_to_cell(self.pos()[:2])[0]
        ranked = EX.rank_frontiers(clusters, robot_cell, self.grid.res)
        for _util, _d, c in ranked[:12]:
            cell = EX.pick_goal_cell(c, blocked)
            if cell is None:
                continue
            key = (cell[0] // 3, cell[1] // 3)
            if self.blacklist.get(key, 0) > self.tick:
                continue
            goal_xy = self.grid.cell_to_world(np.array(cell))[0]
            path = self._plan_to(goal_xy, blocked, unknown)
            if path is not None and len(path) > 1:
                return goal_xy, path
            self.blacklist[key] = self.tick + int(20 * C.PLANNER_HZ)
        return None, None

    def update_perception(self, depth, eye=None, fwd=None, up=None, right=None):
        """Feed the live depth frame to the reactive guard."""
        self.safety.update_from_depth(depth, eye, fwd, up, right)

    def _watchdog(self):
        """Detect and break out of no-progress situations."""
        p = self.pos()
        if np.linalg.norm(p - self._stall_ref) > 0.7:
            self._stall_ref = p.copy()
            self._stall_ticks = 0
            # making progress -- sink back toward the requested altitude
            if self.cruise_alt > self.base_alt + 0.01:
                self.cruise_alt = max(self.base_alt, self.cruise_alt - 0.1)
            return False
        self._stall_ticks += 1
        if self._stall_ticks < int(14 * C.PLANNER_HZ):
            return False

        self._stall_ticks = 0
        self._stall_ref = p.copy()
        if self.goal_world is not None:
            cell = self.grid.world_to_cell(self.goal_world[:2])[0]
            self.blacklist[(cell[0] // 3, cell[1] // 3)] = self.tick + int(45 * C.PLANNER_HZ)
        self.follower.set_path(None)
        # climb a little to try to clear whatever is pinning us
        if self.cruise_alt < self.base_alt + 2.5:
            self.cruise_alt = min(self.base_alt + 2.5, self.cruise_alt + 1.0)
            self.log(f"No progress -- abandoning goal, climbing to {self.cruise_alt:.1f} m.")
        else:
            self.log("No progress -- abandoning goal and replanning.")
        return True

    def replan(self):
        """Called at PLANNER_HZ."""
        self.tick += 1
        blocked, unknown = self._blocked_and_unknown()
        self.safety.blocked = blocked
        if self.state not in (EXPLORE, GOTO, RETURN):
            self._stall_ticks = 0
            return
        self._watchdog()

        if self.state in (GOTO, RETURN):
            if self.goal_world is None:
                self.state = HOVER
                return
            if np.linalg.norm(self.pos()[:2] - self.goal_world[:2]) < C.GOAL_REACHED_RADIUS:
                if self.state == RETURN:
                    self.log("Home reached. Landing.")
                    self.state = LANDING
                else:
                    self.log("Waypoint reached.")
                    self.hold = np.array([self.goal_world[0], self.goal_world[1],
                                          self.cruise_alt])
                    self.state = HOVER
                self.follower.set_path(None)
                return
            path = self._plan_to(self.goal_world[:2], blocked, unknown)
            if path is None:
                # no route yet -- creep toward it, the map may open up
                self.follower.set_path(np.array([[self.goal_world[0],
                                                  self.goal_world[1],
                                                  self.cruise_alt]]))
            else:
                self.follower.set_path(path)
                self.path_world = path
            return

        # EXPLORE
        if self.follower.active and not self.follower.finished(self.pos()):
            # keep going, but verify the path is still clear
            pts = self.follower.path[self.follower.idx:]
            cells = self.grid.world_to_cell(pts[:, :2])
            inb = self.grid.in_bounds(cells)
            if inb.all() and not blocked[cells[:, 0], cells[:, 1]].any():
                return
        goal_xy, path = self._next_frontier(blocked, unknown)
        if path is None:
            s = self.grid.stats()
            airborne = self.pos()[2] > 0.8
            # Cold start: with an empty map there are no frontiers yet, because
            # a frontier is a *known-free* cell touching the unknown. Spin in
            # place to bootstrap the map before concluding anything.
            if not airborne or s["free"] < 250:
                self._bootstrap_ticks += 1
                if self._bootstrap_ticks < int(30 * C.PLANNER_HZ):
                    return
            if not self.explore_done:
                self.log(f"No reachable frontiers left -- exploration complete "
                         f"({s['explored_pct']:.1f}% of the grid mapped). Hovering.")
                self.explore_done = True
            p = self.pos()
            self.hold = np.array([p[0], p[1], self.cruise_alt])
            self.state = HOVER
            return
        self._bootstrap_ticks = 0
        self.goal_world = np.array([goal_xy[0], goal_xy[1], self.cruise_alt])
        self.follower.set_path(path)
        self.path_world = path

    # ------------------------------------------------------------------- tick
    def setpoint(self, dt):
        """Mission setpoint, passed through the reactive safety filter."""
        sp, yaw = self._raw_setpoint(dt)
        if self.state in (LANDED, LANDING):
            return sp, yaw
        safe = self.safety.filter(self.pos(), sp, yaw)
        if self.safety.tripped:
            if not self._guard_was_on:
                self.guard_events += 1
            self._guard_was_on = True
            if self.tick - self._last_guard_log > int(15 * C.PLANNER_HZ):
                self._last_guard_log = self.tick
                self.log(f"Avoiding an obstacle ({self.safety.last_reason}); "
                         f"{self.guard_events} avoidances so far.")
        else:
            self._guard_was_on = False
        self._bootstrap_ticks = 0
        return safe, yaw

    def _raw_setpoint(self, dt):
        """Return (pos_setpoint, yaw_setpoint) from the mission state machine."""
        p = self.pos()

        if self.state == LANDED:
            return np.array([p[0], p[1], 0.05]), self.yaw_sp

        if self.state == TAKEOFF:
            if p[2] > self.cruise_alt - 0.25:
                self.log(f"Airborne at {p[2]:.1f} m.")
                self.state = HOVER
                self.hold = np.array([p[0], p[1], self.cruise_alt])
            return self.hold, self.yaw_sp

        if self.state == LANDING:
            tgt = np.array([p[0], p[1], 0.02])
            if p[2] < 0.12:
                self.state = LANDED
                self.log("Landed.")
            return tgt, self.yaw_sp

        if self.state == HOVER:
            # slow yaw sweep so the camera keeps refreshing the map
            self.scan_yaw += 0.35 * dt
            self.yaw_sp = self.scan_yaw
            return self.hold, self.yaw_sp

        if self.state == ORBIT:
            self.orbit_angle += (C.MAX_SPEED_XY * 0.45 / self.orbit_radius) * dt
            tgt = np.array([
                self.orbit_center[0] + self.orbit_radius * np.cos(self.orbit_angle),
                self.orbit_center[1] + self.orbit_radius * np.sin(self.orbit_angle),
                self.cruise_alt])
            look = self.orbit_center - tgt[:2]
            self.yaw_sp = float(np.arctan2(look[1], look[0]))
            return tgt, self.yaw_sp

        # EXPLORE / GOTO / RETURN -> follow the path
        tgt = self.follower.target(p)
        if tgt is None:
            # no route yet -- sweep the camera around to acquire the map
            self.scan_yaw += 0.9 * dt
            self.yaw_sp = self.scan_yaw
            return np.array([p[0], p[1], self.cruise_alt]), self.yaw_sp
        d = tgt[:2] - p[:2]
        if np.linalg.norm(d) > 0.35:
            desired = float(np.arctan2(d[1], d[0]))
            err = np.arctan2(np.sin(desired - self.yaw_sp),
                             np.cos(desired - self.yaw_sp))
            self.yaw_sp += np.clip(err, -2.0 * dt, 2.0 * dt)
        return tgt, self.yaw_sp
