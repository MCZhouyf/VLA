"""Cumulative pose perturbation for the learned-goal grid planner."""

import math
import random


LEVELS = ((0.,0.),(.01,.05),(.02,.1),(.05,.2))


class PoseRandomWalk:
    def __init__(self, seed, position_sigma, yaw_sigma):
        self.rng = random.Random(f"t1-pose-drift:{seed}")
        self.sigma = (position_sigma,position_sigma,yaw_sigma)
        self.bias = [0.,0.,0.]
        self.samples = 0
        self.sum_squares = [0.,0.,0.]

    def observe(self, pose):
        # A shared origin at t=0; each transition adds one independent increment.
        if self.samples:
            for i,sigma in enumerate(self.sigma):
                self.bias[i] += self.rng.gauss(0.,sigma)
        self.samples += 1
        for i,value in enumerate(self.bias):
            self.sum_squares[i] += value*value
        x,z,yaw = (a+b for a,b in zip(pose,self.bias,strict=True))
        return x,z,(yaw+180)%360-180

    def report(self, final_transition):
        if final_transition:
            # The last executed action follows the final policy query by one step.
            self.observe((0.,0.,0.))
        x,z,yaw = self.bias
        return dict(samples=self.samples,endpoint_horizontal_error=math.hypot(x,z),
                    endpoint_yaw_error=abs((yaw+180)%360-180),
                    horizontal_rmse=math.sqrt(sum(self.sum_squares[:2])/self.samples),
                    yaw_rmse=math.sqrt(self.sum_squares[2]/self.samples))


def install_drift(evaluator, args, pointer_weights, sigmas):
    from t1_phase3e_pointer_eval import build_pointer_policy, load_pointer
    from t1_respawn import record_config

    if tuple(sigmas) not in LEVELS:
        raise ValueError("Expected a registered cumulative drift level")
    pointer = load_pointer(pointer_weights,args.room_weights)
    policies = {}

    class DriftPolicy:
        def __init__(self, models, outbound, seed, shuffle_visual, tracking_repair=False):
            self.walk = PoseRandomWalk(seed,*sigmas)
            measured = [(image,self.walk.observe(pose),*rest) for image,pose,*rest in outbound]
            self.policy = build_pointer_policy(models,measured,seed,shuffle_visual,pointer,"grid")
            # Find the corresponding true write location for destination scoring after the trial.
            index = next(i for i,frame in enumerate(measured) if frame[1][:2]==self.policy.goal_point)
            self.true_goal = tuple(outbound[index][1][:2])
            self.slot = -1
            policies[seed] = self

        def __call__(self, info):
            player = info["player_pos"]
            fields = ("x","z","yaw")
            measured = self.walk.observe(tuple(float(player[key]) for key in fields))
            return self.policy({"player_pos":dict(zip(fields,measured,strict=True))})

        def corrective_yaw(self):
            return self.policy.corrective_yaw()

    run_seed = evaluator.run_seed

    def score_lane(options, cases, controller, models, emit):
        expected = {case["scenario_seed"]:case for case in cases}
        def logged(row):
            distance,seed = row[:2]
            policy = policies.pop(seed)
            candidates = expected[seed]["candidate_positions"]
            slot = min(range(len(candidates)),key=lambda i:math.dist(policy.true_goal,candidates[i]))
            record_config(args.output,f"d{distance}-seed{seed}-drift",policy.walk.report(final_transition=bool(row[4])))
            offset = len(evaluator.FIELDS)
            emit((*row[:offset],slot,*row[offset+1:]))
        return run_seed(options,cases,controller,models,logged)

    evaluator.run_seed = score_lane
    evaluator.GridPlanPolicy = DriftPolicy
