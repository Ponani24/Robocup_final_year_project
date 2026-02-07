from agent.Base_Agent import Base_Agent
from math_ops.Math_Ops import Math_Ops as M
import math
import numpy as np

from strategy.Assignment import role_assignment 
from strategy.Strategy import Strategy 
from formation.Formation import GenerateBasicFormation


class Agent(Base_Agent):
    def __init__(self, host: str, agent_port: int, monitor_port: int, unum: int,
                 team_name: str, enable_log, enable_draw, wait_for_server=True, is_fat_proxy=False) -> None:
        
        robot_type = (0,1,1,1,2,3,3,3,4,4,4)[unum-1]
        super().__init__(host, agent_port, monitor_port, unum, robot_type, team_name, enable_log, enable_draw, True, wait_for_server, None)

        self.enable_draw = enable_draw
        self.state = 0  # 0-Normal, 1-Getting up, 2-Kicking
        self.kick_direction = 0
        self.kick_distance = 0
        self.fat_proxy_cmd = "" if is_fat_proxy else None
        self.fat_proxy_walk = np.zeros(3)

        self.init_pos = ([-14,0],[-9,-5],[-9,0],[-9,5],[-5,-5],[-5,0],[-5,5],[-1,-6],[-1,-2.5],[-1,2.5],[-1,6])[unum-1]


    def beam(self, avoid_center_circle=False):
        r = self.world.robot
        pos = self.init_pos[:]
        self.state = 0

        if avoid_center_circle and np.linalg.norm(self.init_pos) < 2.5:
            pos[0] = -2.3 

        if np.linalg.norm(pos - r.loc_head_position[:2]) > 0.1 or self.behavior.is_ready("Get_Up"):
            self.scom.commit_beam(pos, M.vector_angle((-pos[0], -pos[1])))
        else:
            if self.fat_proxy_cmd is None:
                self.behavior.execute("Zero_Bent_Knees_Auto_Head")
            else:
                self.fat_proxy_cmd += "(proxy dash 0 0 0)"
                self.fat_proxy_walk = np.zeros(3)


    def move(self, target_2d=(0,0), orientation=None, is_orientation_absolute=True,
             avoid_obstacles=True, priority_unums=[], is_aggressive=False, timeout=3000):
        r = self.world.robot

        if self.fat_proxy_cmd is not None:
            self.fat_proxy_move(target_2d, orientation, is_orientation_absolute)
            return

        if avoid_obstacles:
            target_2d, _, distance_to_final_target = self.path_manager.get_path_to_target(
                target_2d, priority_unums=priority_unums, is_aggressive=is_aggressive, timeout=timeout)
        else:
            distance_to_final_target = np.linalg.norm(target_2d - r.loc_head_position[:2])

        self.behavior.execute("Walk", target_2d, True, orientation, is_orientation_absolute, distance_to_final_target)


    def kick(self, kick_direction=None, kick_distance=None, abort=False, enable_pass_command=False):
        min_opp_dist = getattr(self.world, 'min_opponent_ball_dist', 10.0)

        if min_opp_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = kick_direction if kick_direction is not None else self.kick_direction
        self.kick_distance = kick_distance if kick_distance is not None else self.kick_distance

        if self.fat_proxy_cmd is None:
            return self.behavior.execute("Basic_Kick", self.kick_direction, abort)
        else:
            return self.fat_proxy_kick()


    def kickTarget(self, strategyData, mypos_2d=(0,0), target_2d=(0,0), abort=False, enable_pass_command=False):
        ball_pos = np.array(self.world.ball_abs_pos[:2])
        vector_to_target = np.array(target_2d) - ball_pos
        kick_direction = np.degrees(np.arctan2(vector_to_target[1], vector_to_target[0]))
        kick_distance = np.linalg.norm(vector_to_target)

        if strategyData.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = kick_direction
        self.kick_distance = kick_distance

        if self.fat_proxy_cmd is None:
            return self.behavior.execute("Basic_Kick", self.kick_direction, abort)
        else:
            return self.fat_proxy_kick()


    def think_and_send(self):
        behavior = self.behavior
        strategyData = Strategy(self.world)

        if strategyData.play_mode == self.world.M_GAME_OVER:
            pass
        elif strategyData.PM_GROUP == self.world.MG_ACTIVE_BEAM:
            self.beam()
        elif strategyData.PM_GROUP == self.world.MG_PASSIVE_BEAM:
            self.beam(True)
        elif self.state == 1 or (behavior.is_ready("Get_Up") and self.fat_proxy_cmd is None):
            self.state = 0 if behavior.execute("Get_Up") else 1
        else:
            if strategyData.play_mode != self.world.M_BEFORE_KICKOFF:
                self.select_skill(strategyData)
            else:
                pass

        self.radio.broadcast()

        if self.fat_proxy_cmd is None:
            self.scom.commit_and_send(strategyData.robot_model.get_command())
        else:
            self.scom.commit_and_send(self.fat_proxy_cmd.encode())
            self.fat_proxy_cmd = ""


    def select_skill(self, strategyData):
        drawer = self.world.draw
        ball_position = np.array(self.world.ball_abs_pos[:2])
        mypos_2d = np.array(strategyData.mypos)
        my_unum = strategyData.player_unum

        # Find closest player
        all_positions = strategyData.teammate_positions + [strategyData.mypos]
        distances = [np.linalg.norm(np.array(pos) - ball_position) for pos in all_positions]
        closest_index = np.argmin(distances)
        closest_unum = closest_index + 1 if closest_index < len(strategyData.teammate_positions) else my_unum

        # -------------------- KICKER --------------------
        if my_unum == closest_unum:
            dist_to_ball = np.linalg.norm(mypos_2d - ball_position)
            goal_pos = np.array([15.0, 0.0])
            to_goal = goal_pos - ball_position
            approach_ori = np.degrees(np.arctan2(to_goal[1], to_goal[0]))

            # Kick earlier if close enough
            if dist_to_ball < 0.35:
                return self.kick(kick_direction=approach_ori)
            else:
                approach_offset = 0.25 if dist_to_ball > 0.6 else 0.15
                approach_pos = ball_position - approach_offset * (to_goal / np.linalg.norm(to_goal))
                return self.move(approach_pos, orientation=approach_ori)

        # -------------------- NON-KICKER --------------------
        else:
            formation_positions = GenerateBasicFormation(ball_position)
            point_preferences = role_assignment(strategyData.teammate_positions, formation_positions)
            strategyData.my_desired_position = point_preferences[my_unum]

            dx, dy = strategyData.my_desired_position[0] - mypos_2d[0], strategyData.my_desired_position[1] - mypos_2d[1]
            strategyData.my_desired_orientation = np.degrees(np.arctan2(dy, dx))

            return self.move(strategyData.my_desired_position, orientation=strategyData.my_desired_orientation)


    # -------------------- Fat proxy methods --------------------
    def fat_proxy_kick(self):
        w = self.world
        r = self.world.robot 
        ball_2d = w.ball_abs_pos[:2]
        my_head_pos_2d = r.loc_head_position[:2]

        if np.linalg.norm(ball_2d - my_head_pos_2d) < 0.50:  # relaxed threshold
            self.fat_proxy_cmd += f"(proxy kick 100 {M.normalize_deg(self.kick_direction - r.imu_torso_orientation):.2f} 20)"
            self.fat_proxy_walk = np.zeros(3)
            return True
        else:
            self.fat_proxy_move(ball_2d - np.array([-0.1, 0]), None, True)
            return False


    def fat_proxy_move(self, target_2d, orientation, is_orientation_absolute):
        r = self.world.robot
        target_dist = np.linalg.norm(target_2d - r.loc_head_position[:2])
        target_dir = M.target_rel_angle(r.loc_head_position[:2], r.imu_torso_orientation, target_2d)

        if target_dist > 0.1 and abs(target_dir) < 25:
            self.fat_proxy_cmd += f"(proxy dash 100 0 0)"
            return

        if target_dist < 0.1:
            if is_orientation_absolute:
                orientation = M.normalize_deg(orientation - r.imu_torso_orientation)
            target_dir = np.clip(orientation, -60, 60)
            self.fat_proxy_cmd += f"(proxy dash 0 0 {target_dir:.1f})"
        else:
            self.fat_proxy_cmd += f"(proxy dash 60 0 {target_dir:.1f})"
