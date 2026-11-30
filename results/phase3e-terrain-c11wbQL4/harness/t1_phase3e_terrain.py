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
        if self.checking_ground:
            # The scored 30-block route and both enclosures lie within this square.
            points = [(self.x+dx,self.z+dz) for dx in (-45,0,45) for dz in (-45,0,45)]
            blocks = [(x,self.y-1,z,"grass_block") for x,z in points]
            blocks += [(x,self.y+1,z,"air") for x,z in points]
        PairedArena.check_materials(self,blocks)

    def check_terrain(self, blocks):
        equivalents = {"dirt":("grass_block",), "air":("cave_air","void_air")}
        for start in range(0,len(blocks),3):
            group = blocks[start:start+3]
            try:
                PairedArena.check_materials(self,group)
                continue
            except RuntimeError:
                pass
            for x,y,z,material in group:
                for candidate in (material,*equivalents.get(material,())):
                    try:
                        PairedArena.check_materials(self,[(x,y,z,candidate)])
                    except RuntimeError:
                        continue
                    if candidate!=material:
                        print(f"Terrain sample {(x,y,z)} is {candidate} after placing {material}",flush=True)
                    break
                else:
                    raise RuntimeError(f"Unverified terrain sample {(x,y,z,material)}")

    def layout(self, seed, distance):
        if distance!=30:
            raise ValueError("The registered terrain probe uses 30-block episodes")
        scene = super().layout(seed,distance)
        scene["terrain"] = terrain_layout(seed,self.layer)
        scene["ground_sample_radius"] = 45
        return scene

    def establish(self, layout, goal_slot):
        super().establish(layout,goal_slot)
        checks, placements = [], []
        for left,start,right,end,low,high,material in layout["terrain"]["boxes"]:
            ax,az = map(math.floor,self.project(left,start))
            bx,bz = map(math.floor,self.project(right,end))
            x0,x1 = sorted((ax,bx))
            z0,z1 = sorted((az,bz))
            placements.append((x0,self.y+low,z0,x1,self.y+high,z1,material))
            for x,z in {(x0,z0),(x1,z1),((x0+x1)//2,(z0+z1)//2)}:
                checks.append((x,self.y+high,z,material))
        bounds = f"{self.x-45} {self.z-45} {self.x+45} {self.z+45}"
        self.command(f"/forceload add {bounds}")
        self.settle(24)
        try:
            for attempt in range(2):
                for placement in placements:
                    self.fill(*placement)
                self.settle(24)
                try:
                    self.check_terrain(checks)
                    break
                except RuntimeError:
                    if attempt:
                        raise
        finally:
            self.command(f"/forceload remove {bounds}")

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
