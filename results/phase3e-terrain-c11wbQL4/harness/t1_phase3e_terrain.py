"""Seeded return-corridor terrain in the original v3 arena."""

import math
import random

from t1_dual_enclosure import EnclosureArena
from t1_phase3e_pairs import PairedArena
from t1_phase3e_repaired_scene import GroundRepairedArena
from t1_v4 import bearing


LAYERS = ("elevation","steps","water","trees")


def terrain_layout(seed, layer):
    """Describe terrain in coordinates relative to the outbound corridor."""
    rng = random.Random(f"t1-v3-terrain-{layer}:{seed}")
    boxes = []
    bypass = []

    def add_bounds(left, start, right, end, down, up, material):
        boxes.append((left,start,right,end,down,up,material))

    if layer=="elevation":
        sign = rng.choice((-1,1))
        profile = [sign * value for value in (1,2,1,0,-1,-2,-1,0)]
        widths = [rng.randint(1,2) for _ in profile]
        first = rng.randint(4,6)
        depth = first
        for height, width in zip(profile,widths,strict=True):
            last = depth+width-1
            if height<0:
                add_bounds(-8,depth,8,last,-4,height-1,"dirt")
                add_bounds(-8,depth,8,last,height,-1,"air")
            elif height>0:
                add_bounds(-8,depth,8,last,0,height-1,"dirt")
            depth = last+1
        details = dict(start_depth=first,profile=profile,widths=widths)
    elif layer=="steps":
        depths = sorted(rng.sample((4,8,12,16,20),rng.randint(2,4)))
        for depth in depths:
            add_bounds(-7,depth,7,depth+1,0,0,"stone")
        details = dict(step_depths=depths)
    elif layer=="water":
        depths = sorted(rng.sample((5,11,17),rng.randint(1,3)))
        for depth in depths:
            add_bounds(-7,depth,7,depth+2,-2,-2,"clay")
            add_bounds(-7,depth,7,depth+2,-1,-1,"water")
        details = dict(pool_depths=depths)
    elif layer=="trees":
        depths = sorted(rng.sample((5,10,15,20),rng.randint(2,3)))
        trunks = []
        for depth in depths:
            side = rng.choice((-1,0,1))
            trunks.append((side,depth))
            add_bounds(side,depth,side,depth,0,3,"oak_log")
            add_bounds(side-1,depth-1,side+1,depth+1,4,4,"oak_leaves[persistent=true]")
            # Keep the oracle path's turns broad enough for its six-block lookahead.
            detour = -4 if side>=0 else 4
            bypass.extend(((detour,depth-2),(detour,depth+2)))
        shrubs = [(rng.choice((-7,7)),depth) for depth in depths]
        for side,depth in shrubs:
            add_bounds(side,depth,side,depth,0,0,"oak_leaves[persistent=true]")
        details = dict(trunks=trunks,shrubs=shrubs)
    else:
        raise ValueError(f"Unknown terrain layer {layer}")
    return dict(layer=layer,boxes=boxes,bypass=bypass,**details)


class TerrainArena(GroundRepairedArena):
    def __init__(self, world, layer, effects=True):
        self.layer = layer
        super().__init__(world,effects=effects)

    def check_blocks(self, blocks):
        try:
            return super().check_blocks(blocks)
        except RuntimeError:
            if not self.checking_ground:
                raise
        # Refill from a vantage point over each failing edge chunk. The pieces
        # cover the pre-existing platform samples away from the scored corridor.
        for x,y,z,material in blocks:
            try:
                PairedArena.check_materials(self,[(x,y,z,material)])
                continue
            except RuntimeError:
                pass
            x0,z0 = max(x-2,self.x-110),max(z-2,self.z-110)
            x1,z1 = min(x+2,self.x+110),min(z+2,self.z+110)
            self.command(f"/forceload add {x0} {z0} {x1} {z1}")
            self.command("/gamerule fallDamage false")
            self.command(f"/tp @p {x+.5} {min(self.y+32,240)} {z+.5}")
            self.settle(48)
            if material=="air":
                self.fill(x0,self.y,z0,x1,255,z1,"air")
            else:
                self.fill(x0,y,z0,x1,y,z1,material)
            self.settle(24)
            PairedArena.check_materials(self,[(x,self.y-1,z,"grass_block")])
            candidates = ("air","cave_air","void_air") if material=="air" else (material,)
            condition = " ".join(f"unless block {x} {y} {z} minecraft:{kind}" for kind in candidates)
            self.command("/clear @p minecraft:paper")
            self.command("/give @p minecraft:paper 1")
            self.command(f"/execute {condition} run clear @p minecraft:paper")
            self.settle()
            if not any(slot["type"].split(":")[-1]=="paper" for slot in self.info["inventory"].values()):
                raise RuntimeError(f"Ground sample still failed near the loaded edge: {(x,y,z,material)}")
            self.command("/clear @p minecraft:paper")
            self.ground_repairs.append(dict(sample=[x,y,z],edge_chunk_reload=True,bounds=(x0,z0,x1,z1)))
        spawn = self.native_spawn
        self.command(f"/tp @p {spawn['x']} {spawn['y']} {spawn['z']} {spawn['yaw']} {spawn['pitch']}")
        self.settle(8)
        self.command("/gamerule fallDamage true")
        print(f"Verified ground after edge chunk reload: {self.ground_repairs}",flush=True)

    def layout(self, seed, distance):
        if distance!=30:
            raise ValueError("The registered terrain probe uses 30-block episodes")
        scene = super().layout(seed,distance)
        scene["terrain"] = terrain_layout(seed,self.layer)
        return scene

    def establish(self, layout, goal_slot):
        super().establish(layout,goal_slot)
        checks = []
        for left,start,right,end,low,high,material in layout["terrain"]["boxes"]:
            ax,az = map(math.floor,self.project(left,start))
            bx,bz = map(math.floor,self.project(right,end))
            x0,x1 = sorted((ax,bx))
            z0,z1 = sorted((az,bz))
            self.fill(x0,self.y+low,z0,x1,self.y+high,z1,material)
            for x,z in {(x0,z0),(x1,z1),((x0+x1)//2,(z0+z1)//2)}:
                checks.append((x,self.y+high,z,material))
        self.settle(24)
        self.check_blocks(checks)

    def return_targets(self, layout, slot):
        detours = [self.project(*waypoint) for waypoint in reversed(layout["terrain"]["bypass"])]
        return [*detours,*super().return_targets(layout,slot)]

    def traverse_outbound(self, layout):
        detours = layout["terrain"]["bypass"]
        if not detours:
            return super().traverse_outbound(layout)
        # Record the stock v3 room visits first, then use the same detour in reverse.
        first = self.project(*detours[0])
        prefix = dict(layout,endpoint=layout["corridor"],return_pose=dict(
            layout["return_pose"],yaw=bearing(layout["corridor"],first)))
        cues = EnclosureArena.traverse_outbound(self,prefix)
        layout["room_frame_indices"] = prefix["room_frame_indices"]
        for point in [*(self.project(*step) for step in detours),layout["endpoint"]]:
            _,reached,_ = self.drive(point,.35,850,record=True)
            if not reached:
                raise RuntimeError(f"Outbound teacher missed terrain detour {point}")
        self.face(layout["return_pose"]["yaw"],record=True)
        return cues
