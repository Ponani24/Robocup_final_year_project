import math
import numpy as np
from math_ops.Math_Ops import Math_Ops as M
from formation.Formation import GenerateBasicFormation



class Strategy():
    def __init__(self, world):
        self.world = world   # <--- Add this
        self.play_mode = world.play_mode
        self.robot_model = world.robot  
        self.my_head_pos_2d = self.robot_model.loc_head_position[:2]
        self.player_unum = self.robot_model.unum
        self.mypos = (world.teammates[self.player_unum-1].state_abs_pos[0],world.teammates[self.player_unum-1].state_abs_pos[1])
       
        self.side = 1
        if world.team_side_is_left:
            self.side = 0

        self.teammate_positions = [teammate.state_abs_pos[:2] if teammate.state_abs_pos is not None ##get positions of my players
                                    else None
                                    for teammate in world.teammates
                                    ]##get positions of my players
        
        self.opponent_positions = [opponent.state_abs_pos[:2] if opponent.state_abs_pos is not None ##get positions of opponents
                                    else None
                                    for opponent in world.opponents
                                    ] ##get positions of opponents



        

        self.team_dist_to_ball = None #distance of team from ball
        self.team_dist_to_oppGoal = None #distance to the the goal posy
        self.opp_dist_to_ball = None #distance opponets from ball

        self.prev_important_positions_and_values = None
        self.curr_important_positions_and_values = None
        self.point_preferences = None
        self.combined_threat_and_definedPositions = None

        #ball and goal information
        self.my_ori = self.robot_model.imu_torso_orientation
        self.ball_2d = world.ball_abs_pos[:2]
        self.ball_vec = self.ball_2d - self.my_head_pos_2d
        self.ball_dir = M.vector_angle(self.ball_vec)
        self.ball_dist = np.linalg.norm(self.ball_vec)
        self.ball_sq_dist = self.ball_dist * self.ball_dist # for faster comparisons
        self.ball_speed = np.linalg.norm(world.get_ball_abs_vel(6)[:2])
        
        self.goal_dir = M.target_abs_angle(self.ball_2d,(15.05,0)) #angle of ball from opponents goal post

        self.PM_GROUP = world.play_mode_group

        self.slow_ball_pos = world.get_predicted_ball_pos(0.5) # predicted future 2D ball position when ball speed <= 0.5 m/s

        # list of squared distances between teammates (including self) and slow ball (sq distance is set to 1000 in some conditions)
        self.teammates_ball_sq_dist = [np.sum((p.state_abs_pos[:2] - self.slow_ball_pos) ** 2)  # squared distance between teammate and ball
                                  if p.state_last_update != 0 and (world.time_local_ms - p.state_last_update <= 360 or p.is_self) and not p.state_fallen
                                  else 1000 # force large distance if teammate does not exist, or its state info is not recent (360 ms), or it has fallen
                                  for p in world.teammates ] 
                                #distance between palyers and the balls




        # list of squared distances between opponents and slow ball (sq distance is set to 1000 in some conditions)
        self.opponents_ball_sq_dist = [np.sum((p.state_abs_pos[:2] - self.slow_ball_pos) ** 2)  # squared distance between teammate and ball
                                  if p.state_last_update != 0 and world.time_local_ms - p.state_last_update <= 360 and not p.state_fallen
                                  else 1000 # force large distance if opponent does not exist, or its state info is not recent (360 ms), or it has fallen
                                  for p in world.opponents ]
                                #distance between opponents and the balls




        self.min_teammate_ball_sq_dist = min(self.teammates_ball_sq_dist)
        self.min_teammate_ball_dist = math.sqrt(self.min_teammate_ball_sq_dist)   # distance between ball and closest teammate
        self.min_opponent_ball_dist = math.sqrt(min(self.opponents_ball_sq_dist)) # distance between ball and closest opponent

        self.active_player_unum = self.teammates_ball_sq_dist.index(self.min_teammate_ball_sq_dist) + 1

        self.my_desired_position = self.mypos #players target state/position
        self.my_desired_orientation = self.ball_dir


    def GenerateTeamToTargetDistanceArray(self, target, world):
        for teammate in world.teammates:
            pass
        

    def IsFormationReady(self, point_preferences):
        
        is_formation_ready = True
        for i in range(1, 6):
            if i != self.active_player_unum: 
                teammate_pos = self.teammate_positions[i-1]

                if not teammate_pos is None:

                    distance = np.sum((teammate_pos - point_preferences[i]) **2)
                    if(distance > 0.3):
                        is_formation_ready = False

        return is_formation_ready

    def GetDirectionRelativeToMyPositionAndTarget(self,target):#get angle direction
        target_vec = target - self.my_head_pos_2d
        target_dir = M.vector_angle(target_vec)

        return target_dir

    ##newly added functions

    def team_has_ball(self):
        """Check if any teammate is close enough to control the ball."""
        for teammate in self.world.teammates:
            if teammate.has_ball(self.world):
                return True
        return False

    def update_team_state(self):
        """Determine if we should attack or defend."""
        if self.team_has_ball():
            self.world.team_state = "attack"
        else:
            self.world.team_state = "defend"

    def assign_roles(self):
        ball = self.world.ball
        closest = min(self.world.teammates, key=lambda p: p.distance_to(ball))
        closest.role = "attacker"
        for player in self.world.teammates:
            if player == closest:
                continue
            if self.world.team_state == "attack":
                player.role = "support"
            else:
                player.role = "defender"

    def execute_attack_plan(self):
        for player in self.world.teammates:
            if player.role == "attacker":
                if player.has_ball(self.world):
                    if player.can_shoot(self.world):
                        player.shoot_towards_goal(self.world)
                    else:
                        target = player.choose_pass_target(self.world.teammates)
                        if target:
                            player.pass_ball(target)
                        else:
                            player.dribble(self.world)
                else:
                    player.move_to(self.world.ball.position)
            elif player.role == "support":
                player.move_to(self.world.support_position())
            elif player.role == "defender":
                player.hold_position()

    def execute_defense_plan(self):
        """Defensive organization."""
        for player in self.world.teammates:
            if player.role == "defender":
                player.defend(self.world)
            else:
                # Supporters and attackers fall back
                fallback = self.world.get_defensive_position(player)
                player.move_to(fallback)

    def decide_strategy(self):
        self.update_team_state()
        self.assign_roles()

        if self.world.team_state == "attack":
            self.execute_attack_plan()
        else:
            self.execute_defense_plan()

    def get_game_phase(self,ball_position):
        """
        Determine which phase of play the team is in based on the ball's x position.
        - Defensive: when the ball is close to our goal
        - Balanced: when the ball is near the middle of the field
        - Attacking: when the ball is near the opponent's goal
        """
        if ball_position is None or len(ball_position) < 2:
            return "balanced"

        x = ball_position[0]
        if x < -5:
            return "defensive"
        elif -5 <= x <= 5:
            return "balanced"
        else:
            return "attacking"


    def get_dynamic_formation(self,ball_position):
        """
        Return a formation layout (list of np.array positions)
        depending on the current game phase.
        """
        phase = self.get_game_phase(ball_position)

        if phase == "defensive":
            # Pull defenders back and tighten formation
            formation = [
                np.array([-13, 0]),   # Goalkeeper
                np.array([-10, -2]),  # Left Defender
                np.array([-10, 2]),   # Right Defender
                np.array([-6, -1]),   # Forward Left
                np.array([-6, 1])     # Forward Right
            ]

        elif phase == "balanced":
            # Use the normal base formation
            formation = GenerateBasicFormation(ball_position)

        else:  # Attacking
            # Push defenders and forwards further up
            formation = [
                np.array([-10, 0]),   # Goalkeeper
                np.array([-5, -3]),   # Left Defender
                np.array([-3, 3]),    # Right Defender
                np.array([7, -1]),    # Forward Left
                np.array([12, 0])     # Forward Right
            ]

        return formation
    
    






    
            



    
