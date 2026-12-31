"""Plain-language layer: stage names, help text, parameter help, check sentences with fixes, and suggestions.

Everything a layperson sees comes from here, so the wording lives in one place. Technical names stay in `technical`.
STAGE_GUIDE is the only place stage time estimates live (served by GET /api/stages as estimate_seconds); the numbers
are the measured times in STATUS.md. Stage ids and order come from reference.STAGE_ORDER, model labels from
data/models.yaml.
"""
from __future__ import annotations

import re
import string
from typing import Any

from . import fixnotes, reference
from .reference import STAGE_ORDER

STAGE_GUIDE: dict[str, dict[str, Any]] = {
    "concept": {
        # Seconds per candidate.
        "plain_verb": "Make concept art", "estimate_seconds": 25,
        "help": {"meaning": "The first picture of your asset, drawn from your description.",
                 "why": "Everything later is built from this picture, so get the look right here.",
                 "technical": "Concept image (text-to-image), with a background cutout"},
    },
    "turnaround": {
        "plain_verb": "Check all sides", "estimate_seconds": 180,
        "help": {"meaning": "Views of your asset from the front, sides and back.",
                 "why": "The 3D builder guesses the sides it cannot see; checking them now avoids surprises later.",
                 "technical": "Turnaround views (multi-angle image editing), consistency checks per view"},
    },
    "mesh": {
        "plain_verb": "Build the 3D model", "estimate_seconds": 200,
        "help": {"meaning": "Turns the picture into a textured 3D model sized for your platform.",
                 "why": "This is the model your game will use.",
                 "technical": "Image-to-3D (TRELLIS.2 shape and texture), remesh, decimate, unwrap, bake"},
    },
    "prep": {
        "plain_verb": "Clean up for the game", "estimate_seconds": 100,
        "help": {"meaning": "Turns the model to face forward, sets its real size, puts its anchor point at the base, removes stray bits and checks the textures.",
                 "why": "Game engines expect models at the right scale, facing the right way, with a clean surface and textures painted for that surface.",
                 "technical": "Yaw to face +Z, uniform scale on the category size axis (grid snap and corner pivot for environment), pivot, weld, optional symmetrize with re-bake, manifold cleanup, PBR and baked-light checks"},
    },
    "rig": {
        "plain_verb": "Make it move", "estimate_seconds": 90,
        "help": {"meaning": "Puts a skeleton inside the model, joins the surface to it, and makes the full set of moves for it.",
                 "why": "Without a skeleton the model cannot animate.",
                 "technical": "Auto-rigging (SkinToken), skin weights, procedural idle and walk clips"},
    },
    "export": {
        "plain_verb": "Hand off to the game", "estimate_seconds": 120,
        "help": {"meaning": "Packages the model with detail levels, a collider, textures and animations, and checks it in Unity.",
                 "why": "This is what you drop into your game project.",
                 "technical": "LOD chain, convex collider, FBX and GLB export, Unity prefab build"},
    },
}

# The step names come from reference.STAGE_NAMES, the one source: the plain name leads, the industry term follows.
for _stage, _names in reference.STAGE_NAMES.items():
    STAGE_GUIDE[_stage]["plain_name"] = _names["plain"]
    STAGE_GUIDE[_stage]["technical_short"] = _names["technical"]
    STAGE_GUIDE[_stage]["help"]["technical"] = _names["technical"]

PARAM_HELP: dict[str, dict[str, Any]] = {
    "model": {"simple": True, "help": {"meaning": "Which image model paints the first picture.", "why": "Each has a different look and speed; the suggestion picks one for your style and platform.", "technical": "Diffusion model (the options are the concept models in models.yaml)"}},
    "seed": {"simple": False, "help": {"meaning": "A number that makes the same request give the same picture on the same graphics card.", "why": "Change it to get a different take on the same description. Another card gives a different result from the same seed, so a repeat goes back to the card that made the version when it can.", "technical": "Random seed"}},
    "width": {"simple": False, "help": {"meaning": "Picture width in pixels.", "why": "Bigger is slower; 1024 is right for most assets.", "technical": "Latent width"}},
    "height": {"simple": False, "help": {"meaning": "Picture height in pixels.", "why": "Bigger is slower; 1024 is right for most assets.", "technical": "Latent height"}},
    "steps": {"simple": False, "help": {"meaning": "How many refinement passes the model makes.", "why": "More can add detail but takes longer; the model default is tuned.", "technical": "Sampler steps"}},
    "readiness_block": {"simple": True, "help": {"meaning": "Adds the standard pose and plain background your category needs.", "why": "Keeps the picture in a shape the image-to-3D model and the rigging model (SkinToken) can use.", "technical": "Pipeline-readiness prompt block"}},
    "prompt_override": {"simple": False, "help": {"meaning": "Replace the description for this one attempt.", "why": "Try a different wording without changing the asset.", "technical": "Prompt override"}},
    "views": {"simple": True, "help": {"meaning": "Which sides to draw. For a character, Three-quarter (other side) is drawn too, so both cheeks get painted from a picture; untick it to skip it.",
                                       "why": "The 3D step uses the views to get the back and sides right, and the clean-up step paints the texture from them. Front, left, back and right are also what the other 3D builder (Hunyuan3D) needs.",
                                       "technical": "Turnaround view set; quarter2 is added for humanoids whenever quarter is drawn unless second_quarter is false"},
              "options": {"front": "Front", "left": "Left side", "back": "Back", "right": "Right side", "quarter": "Three-quarter", "quarter2": "Three-quarter (other side)", "top": "Top"}},
    "turn_method": {"simple": True, "help": {"meaning": "How the side, back and three-quarter views are drawn from your picture.",
                                             "why": "Standard works for everything and keeps your look. For a character, all sides in one picture makes the clothes and details match best but looks more photographic. For a rigid prop, shadow-free gives clean white views for the 3D model, with colours a little further from the picture.",
                                             "technical": "standard: multiple-angles LoRA, one job per view; sheet: tarn59 turnaround sheet LoRA, one 2592 x 1088 job split into five figures; shadow_free: berkerdooo camera-angle LoRA from the concept on white. A redraw of a sheet view uses standard."},
                    "options": {"standard": "Standard", "sheet": "All sides in one picture", "shadow_free": "Shadow-free on white"}},
    "lora_strength": {"simple": False, "help": {"meaning": "How strongly the multiple-angles LoRA is applied (the standard way of turning the views only).", "why": "Lower keeps more of the original look; higher turns more reliably.", "technical": "lora_strength (Qwen-Image-Edit-2511 multiple-angles LoRA)"}},
    # Pose for 3D first (docs/HANDS-PLAN.md, "Pose ready results"): off by default. It removed a robot's four tool arms
    # and colourised a black-and-white photo, so the visible hint carries both warnings.
    "pose_ready": {"simple": True, "help": {"meaning": "Redraws your picture once in a wide A-pose (arms well away from the body, feet apart, hands open and empty), so the 3D model gets free arms, legs and fingers; about a minute. A redraw that changed your character (colours, a black-and-white photo coloured in, gloves added, parts removed) is not used. Leave it off when extra arms, claws or tools are part of the design (it removes them).",
                                            "why": "Best for photos and drawings where a hand is in a pocket, holds something such as a cane, or is hidden in a sleeve: a soldier with a cane and a knight in gauntlets both came out with four separate fingers. Anything held is removed on purpose; give it back later with Add an item. Your step 1 picture is not changed, and the redrawn picture is shown first in this step.",
                                            "technical": "pose_ready: one Qwen-Image-Edit pass on the step 1 picture before any view is drawn (files pose_ready_picture, pose_ready_cutout), guarded by buildpose.guard (one retry; refused: files pose_refused_picture, pose_refused_cutout); every view and the 3D build start from it"}},
    "neutral_mouth": {"simple": True, "help": {"meaning": "In the same redraw, gives the face a relaxed, closed mouth. Works only with Pose for 3D first.",
                                               "why": "A grin or an open mouth is painted into the face and shows in every move; a closed mouth suits all of them. New and little tried: compare the face in the redrawn picture with yours.",
                                               "technical": "neutral_mouth: one more sentence in the pose_ready edit prompt"}},
    "auto_reroll": {"simple": True, "help": {"meaning": "Retry a view automatically when it fails the consistency check.", "why": "Saves you clicking regenerate on bad views.", "technical": "Auto re-roll on failed checks"}},
    "second_quarter": {"simple": False, "help": {"meaning": "Draws the second three-quarter view (Three-quarter (other side)) when Three-quarter is drawn. Off by default for characters.",
                                                 "why": "Turn on if the far side of the face or body needs its own three-quarter reference view; leaving it off skips drawing that extra view.",
                                                 "technical": "second_quarter: adds quarter2 after quarter for humanoids when true (default false)"}},
    "engine": {"simple": True, "help": {"meaning": "Which image-to-3D model (builder) to use.", "why": "TRELLIS.2 gives the most detail from one picture; Hunyuan3D uses all four side views, better for long animals.", "technical": "Image-to-3D engine: trellis or hy3d"},
               "options": {"trellis": "TRELLIS (most detail from one picture)", "hy3d": "Hunyuan (uses all four sides; good for long animals)"}},
    "builder": {"simple": True, "help": {"meaning": "Which model builds the 3D shape: TRELLIS.2 from one picture, or Pixal3D from the front, left, back and right pictures together.",
                                         "why": "For a person, all four sides is the usual choice: it sees the front, left, back and right pictures, so the head, ears and back follow your pictures instead of being guessed. It builds from one picture instead when the hair comes from the library, a side picture is missing or did not pass Check all sides, or its model files are not installed. Other kinds of asset build from one picture (TRELLIS.2). Either way your pictures are painted on afterwards.",
                                         "technical": "TRELLIS.2 (one picture) or Pixal3D multi-view (four views, camera angle estimated from the front picture by MoGe-2)"},
                "options": {"trellis2": "TRELLIS.2 (from one picture)", "pixal3d": "Pixal3D (from all four sides)"}},
    "camera_angle": {"simple": False, "help": {"meaning": "For Pixal3D only: how wide the camera's view is taken to be in the four pictures, in degrees. Empty uses the angle estimated from your front picture.",
                                              "why": "The estimate keeps the eyes open on the model; a narrow angle such as 20 can give closed eyelids but on some faces fits the painted face better. Try both and keep the better one.",
                                              "technical": "Pixal3DMultiViewConditioning fov; empty wires MoGe-2's horizontal field of view of the framed front crop (MoGeGeometryToFOV)"}},
    "input_view": {"simple": False, "help": {"meaning": "Which picture the builder starts from.", "why": "A three-quarter view usually gives better depth than a flat front. Left alone, a person is built from the three-quarter view, or from the other three-quarter view when the first one lost the pose of the arms and legs in your picture; a view you pick yourself is always used.", "technical": "Conditioning image selection; input_view_origin records whether the view was chosen by hand"},
                   "options": {"concept": "The first picture", "front": "Front view", "quarter": "Three-quarter view", "quarter2": "Three-quarter view (other side)"}},
    "target_faces": {"simple": True, "help": {"meaning": "Detail level (triangle count): how many triangles the model may have.", "why": "Phones need few, PCs allow more; the platform target sets a good default.", "technical": "Target triangle count (decimation budget)"}},
    "texture_size": {"simple": True, "help": {"meaning": "Sharpness of the painted surface.", "why": "Bigger textures look crisper close up but cost memory; your style and platform set a default (4096 px for characters on PC, Showcase and Max detail, 2048 px for other PC assets).", "technical": "Texture atlas resolution"},
                     "options": {"256": "256 px (smallest, retro looks)", "512": "512 px", "1024": "1024 px", "2048": "2048 px", "4096": "4096 px (largest)"}},
    "upsample": {"simple": False, "help": {"meaning": "Finer colour and shape: builds the model on a finer grid, so colour detail such as faces, eyes and markings, and small shapes, can come out sharper.", "why": "It redoes the whole colour pass, so colours can also shift and results vary: try it as a second version and keep the better one. About 2 to 3 times slower, and very slow for large, bulky objects.", "technical": "TRELLIS.2 upsample resolution"},
                 "options": {"1024": "Normal", "1536": "Finer (about 2 to 3 times slower)"}},
    "tex_steps": {"simple": False, "help": {"meaning": "How carefully the colours are painted: more steps give a richer, more detailed texture.", "why": "More steps can give a richer texture. On props and scenery 12 and 24 looked the same and took the same time, so 24 is the default. The overall tone is then shifted back towards your picture. Use 12 if a model comes out too busy.", "technical": "TRELLIS.2 texture sampler steps"},
                  "options": {"12": "12", "24": "24 (default)"}},
    "head_build": {"simple": True, "help": {"meaning": "Build the head on its own: with hair from the library, the head is built a second time from a close crop of the bald picture and joined to the body at the neck.",
                                            "why": "Built with the whole body, the face gets only a few pixels of the builder's attention and comes out smudged; built on its own it gets real brows, eyes, nose and lips. It adds about 5 minutes. If the head does not fit, the body's own head is kept.",
                                            "technical": "Second TRELLIS.2 build from the top 26 percent of the bald figure; joined by colour at the neck; both textures baked into one atlas (head at most 30 percent of it)"}},
    "head_crop": {"simple": False, "help": {"meaning": "Head crop: how much of the figure, from the top, the head build sees.",
                                            "why": "Smaller crops give the face more detail; a crop that is too tight can come out flat, so it is built again once and otherwise the body's own head is kept.",
                                            "technical": "Share of the figure's height, 0.18 to 0.4 (default 0.26)"}},
    # The lighter hand fix of the 3D step; the side views step's pose_ready already does it (and the build skips it then).
    "hand_edit": {"simple": False, "help": {"meaning": "Redraws only the hands in the picture the 3D model is built from, open with the fingers apart, so the model gets separate fingers; the pose and anything held are meant to stay. Not needed when Pose for 3D first was on in step 2, and leave it off for claws or robot hands, which it can turn into human hands.",
                                            "why": "Use it when step 2 was made without Pose for 3D first and the hands came out as mittens. It changes less than Pose for 3D first, and adds about a minute. Tried on two characters so far.",
                                            "technical": "hand_edit: one Qwen-Image-Edit pass on the build's input picture before TRELLIS (stages/mesh.py HAND_EDIT); skipped when the step 2 version holds a pose_ready picture"}},
    "remesh": {"simple": False, "help": {"meaning": "Rebuild the surface as one solid shell before simplifying.",
                         "why": "On by default for every kind of object. Characters, creatures, props and vehicles: keep it on; it closes holes so the textures are not stretched across them, and it can round a crisp edge a little. Plants: untested so far; thin leaves may come out thicker. Buildings and scenery: keep it on too; with it off a building can come out torn, while the same building came out whole with it on, as a softer shape. After a build, look at the grey views under the model.", "technical": "RemeshMesh (solid sign mode)"}},
    "size_m": {"simple": True, "help": {"meaning": "How big the asset is in the game, in metres, measured the way that makes sense for it: height for people, length for cars and snakes.", "why": "Keeps everything in proportion, so a car is car-sized next to your character.", "technical": "Uniform scale so the extent on size_axis equals size_m"}},
    "face_yaw": {"simple": True, "help": {"meaning": "Which side of the model the game treats as its front.", "why": "Characters walk and cars drive toward their front; if it is wrong, they move sideways.", "technical": "Yaw about Y so the concept front faces +Z"},
                 "options": {"auto": "Automatic", "0": "As built", "90": "Turned a quarter to the left", "180": "Turned around", "270": "Turned a quarter to the right"}},
    "symmetric": {"simple": True, "help": {"meaning": "Mirror one half of the model onto the other.", "why": "Fixes mismatched arms or legs, but the two halves then share one painted side, so it is off unless you turn it on.", "technical": "Symmetrize across X, then re-bake the maps onto the mirrored mesh"}},
    "pivot": {"simple": False, "help": {"meaning": "Where the model's origin sits.", "why": "Feet for characters and props, centre for things that float or spin.", "technical": "Origin placement"},
              "options": {"base": "At the bottom (stands on the ground)", "center": "In the middle (floats or spins)"}},
    # G15 (plan 3.8): scenery on the grid.
    "grid_footprint": {"simple": True, "help": {"meaning": "How many grid squares the piece covers on the ground, wide by deep.",
                                                "why": "Pieces made to whole squares fit together with no gaps or overlaps.",
                                                "technical": "Footprint in grid cells; automatic rounds width and depth to the nearest whole step (at most 15 percent per side)"},
                       "options": {"auto": "Automatic (nearest fit)", "1x1": "1 x 1 squares", "2x1": "2 x 1 squares", "2x2": "2 x 2 squares",
                                   "4x1": "4 x 1 squares", "4x4": "4 x 4 squares"}},
    "grid_height": {"simple": True, "help": {"meaning": "How tall the piece is, rounded to the grid.",
                                             "why": "Walls of the same height line up at the top, and floors sit flush.",
                                             "technical": "Height snapped to half grid steps, or set to the chosen value"},
                    "options": {"auto": "Automatic", "0.5": "Floor (0.5 m)", "1": "Low (1 m)", "3": "Wall (3 m)", "4": "Tall (4 m)"}},
    "grid_m": {"simple": False, "help": {"meaning": "An invisible floor of squares that scenery pieces line up on.",
                                         "why": "Pieces made to the grid fit together with no gaps or overlaps.",
                                         "technical": "Modular grid, grid_m; dimensions rounded to grid steps"},
               "options": {"0.5": "0.5 m", "1": "1 m (standard)", "2": "2 m", "4": "4 m"}},
    "smooth_angle": {"simple": False, "help": {"meaning": "Edges sharper than this angle stay hard.", "why": "Lower keeps more crisp edges; higher looks softer.", "technical": "Auto-smooth crease angle (degrees)"}},
    "template": {"simple": True, "help": {"meaning": "Rig template: which kind of skeleton to build.", "why": "Auto picks from the category: human-style bones map to standard animations, others get a generic skeleton.", "technical": "Skeleton naming template (Mixamo or model names)"},
                 "options": {"auto": "Automatic (from the category)", "mixamo": "Standard human skeleton", "generic": "Fitted to the shape", "none": "No skeleton"}},
    "group_per_vertex": {"simple": False, "help": {"meaning": "How many bones may move one point of the surface.", "why": "4 is the engine standard; more is smoother but slower.", "technical": "Max bone influences per vertex"}},
    "bottom_center_origin": {"simple": False, "help": {"meaning": "Put the skeleton's root at the feet.", "why": "Game engines expect it there.", "technical": "Bottom-centre origin"}},
    "bend_test": {"simple": False, "help": {"meaning": "Bend the joints and show pictures.", "why": "Shows whether the surface follows the bones naturally.", "technical": "Bend test renders at 35 and 90 degrees"}},
    "motion": {"simple": True, "help": {"meaning": "Whether the creature walks, flies or slithers.",
                                        "why": "Decides which animations it gets; change it for a bird that cannot fly or a fish shaped like a snake.",
                                        "technical": "Procedural locomotion mode: legs, wings, wave"},
               "options": {"legs": "Walks on its legs", "wings": "Flies, and walks when it lands", "wave": "Slithers or swims", "none": "Does not move by itself"}},
    "moves": {"simple": True, "help": {"meaning": "Animation clips: the moves made for this character or creature.",
                                       "why": "Leave out moves your game will never use to keep the file smaller.",
                                       "technical": "Library clips retargeted in Blender (retarget.py) for human shapes, else the procedural set (procanim.py)"},
              "options": {"idle": "Stand still", "walk": "Walk", "run": "Run", "turn": "Turn on the spot", "attack": "Attack", "hit": "Get hit", "death": "Die",
                          "jump": "Jump", "crouch": "Crouch", "roll": "Roll", "interact": "Use or pick up",
                          "flap": "Fly", "glide": "Glide", "takeoff": "Take off", "land": "Land", "slither": "Slither or swim"}},
    "clips_source": {"simple": True, "help": {"meaning": "Where the character's moves come from.",
                                              "why": "The move library moves look natural; the built-in moves work for any skeleton and need nothing installed.",
                                              "technical": "CC0 Quaternius Universal Animation Library retargeted in Blender (retarget.py), else procanim.py"},
                     "options": {"auto": "Automatic", "library": "Hand-made library", "procedural": "Built-in moves"}},
    "move_size": {"simple": False, "help": {"meaning": "How big the moves are.", "why": "Small suits heavy or calm creatures, big suits lively ones.",
                                            "technical": "Amplitude 0.7, 1.0, 1.3"},
                  "options": {"small": "Small", "normal": "Normal", "big": "Big"}},
    "move_speed": {"simple": False, "help": {"meaning": "How fast the moves play.", "why": "Match the creature's size and mood.",
                                             "technical": "Clip speed 0.8, 1.0, 1.25"},
                   "options": {"slow": "Slow", "normal": "Normal", "fast": "Fast"}},
    "hitboxes": {"simple": True, "help": {"meaning": "Invisible shapes on each body part that tell the game where an attack landed.",
                                          "why": "Hits count where they look like they land, and you can tell a head hit from an arm hit.",
                                          "technical": "Per-bone trigger capsules and boxes, fitted from skin weights"},
                 "options": {"detailed": "One per body part", "simple": "Just head and body", "none": "None"}},
    "hitbox_fit": {"simple": True, "help": {"meaning": "How tightly the hit boxes wrap the body.",
                                            "why": "Snug is fairer for the player being hit; loose is kinder to the player aiming.",
                                            "technical": "Radius factor 0.9, 1.0 or 1.15 on the 80th-percentile vertex distance"},
                   "options": {"snug": "Snug", "normal": "Normal", "loose": "Loose"}},
    "hitbox_regions": {"simple": False, "help": {"meaning": "Which body parts get a hit box.",
                                                 "why": "Leave out parts your game never needs to tell apart.",
                                                 "technical": "Region ids from hitboxes.json regions_found"},
                       "options": {"head": "Head", "neck": "Neck", "chest": "Chest", "hips": "Hips", "body": "Body", "tail": "Tail",
                                   "upper_arm_l": "Left upper arm", "forearm_l": "Left forearm", "upper_arm_r": "Right upper arm", "forearm_r": "Right forearm",
                                   "thigh_l": "Left thigh", "shin_l": "Left shin", "thigh_r": "Right thigh", "shin_r": "Right shin",
                                   "leg_fl": "Left front leg", "leg_fr": "Right front leg", "leg_bl": "Left back leg", "leg_br": "Right back leg",
                                   "leg_l": "Left leg", "leg_r": "Right leg", "wing_l": "Left wing", "wing_r": "Right wing", "wings": "Wings"}},
    "springs": {"simple": True, "help": {"meaning": "Spring bones (small extra bones that sway on their own): parts that hang clear of the body, such as a ponytail, a braid, a cape or a tail, get a short chain of bones that lags behind the body and settles again.",
                                         "why": "A ponytail or cape that swings makes a character feel alive. Only parts that hang clear of the body can move: hair resting on the shoulders is joined to them in the 3D model, and a short haircut has nothing that hangs. Rigid things such as a sword, a scabbard or a quiver are left alone.",
                                         "technical": "Voxel slices find parts joined to the body at one end only; 2 to 4 bones per chain, weights faded from the root; a 120 Hz spring simulation with the hit boxes as colliders baked into every clip; springs.json and a VgacSpringBones script in Unity"}},
    "movement_shape": {"simple": False, "help": {"meaning": "One simple shape around the whole body that the game uses for walking into walls and standing on floors.",
                                                 "why": "It stays still while the hit boxes move, so movement is smooth and predictable.",
                                                 "technical": "Root CapsuleCollider (direction Y or Z) or BoxCollider"},
                       "options": {"auto": "Automatic (by category)", "upright": "Standing capsule (works with Unity's Character Controller)",
                                   "along": "Lying capsule along the body", "box": "Box", "none": "None"}},
    "lods": {"simple": True, "help": {"meaning": "Detail levels (LOD): smaller copies for far away; each fraction is one copy.", "why": "The game swaps to simpler copies at distance to stay fast.", "technical": "LOD ratios"}},
    "collider": {"simple": True, "help": {"meaning": "Invisible simple shapes the game uses to know where the asset is solid.",
                                          "why": "Without them things pass straight through it; the right shapes keep doorways open and seats usable.",
                                          "technical": "Primitive, convex hull (255-triangle cap), CoACD convex decomposition, or mesh collider (static only)"},
                 "options": {"auto": "Best fit (recommended)", "hull": "One wrapped shape", "decompose": "Several shapes, for hollow things",
                             "mesh": "Exact shape (only for scenery that never moves)", "none": "None"}},
    "collider_max_parts": {"simple": False, "help": {"meaning": "The most separate collision shapes the asset may get.",
                                                     "why": "More shapes fit hollow things better; fewer keep physics cheap, which matters most on phones.",
                                                     "technical": "CoACD max_convex_hull; automatic is 8 for props, 16 for scenery, 6 for vehicles, half on Phone"}},
    "formats": {"simple": True, "help": {"meaning": "Which file types to write.", "why": "FBX for Unity, GLB for Godot and the web.", "technical": "Export formats"},
                "options": {"fbx": "FBX (Unity, Godot)", "glb": "GLB (web, Godot, Blender)"}},
    "unity": {"simple": True, "help": {"meaning": "Also build and check a Unity prefab.", "why": "Confirms the asset works in an engine and gives you a ready prefab.", "technical": "Unity batch import"}},
    "drive_prefab": {"simple": True, "help": {
        "meaning": 'Also builds a second prefab, "(drive)", for a vehicle on wheels: put it above ground in Unity, press Play and drive with the arrow keys or W A S D, Space to brake. Off unless you tick it, and the normal prefab is not changed.',
        "why": 'It needs at least 3 wheels that turn, front and back and left and right, each facing another across the vehicle. Hover, tracks, legs, boats and aircraft get none. When none can be built the "Using it in Unity" lines say why. Weight, springs and speed are worked out from the size of the model and can be changed in Unity.',
        "technical": "drive_prefab; drive.json; -vgacDrive; WheelCollider, VgacDrive.cs"}},
    "clips_library": {"simple": True, "help": {"meaning": "Which free animation set to attach to a human-style skeleton.", "why": "Gives walk, run, jump and more without any animation work.", "technical": "CC0 clip library retargeted through Humanoid"},
                      "options": {"ual1": "Standard human moves (42 animations)", "ual2": "Extra human moves (second library)", "none": "Only its own walk and idle"}},
    "sprites": {"simple": True, "help": {"meaning": "Also render 2D sprite sheets.", "why": "For 2D or top-down games that draw pictures instead of 3D models.", "technical": "8-direction sprite sheets with atlas"}},
    "sprite_directions": {"simple": False, "help": {"meaning": "How many directions to render.", "why": "8 covers top-down games; 4 is enough for side-scrollers.", "technical": "Sprite yaw count"}},
    "sprite_size": {"simple": False, "help": {"meaning": "Pixel size of one sprite frame.", "why": "Match your game's sprite scale.", "technical": "Sprite frame size"}},
    # Phase 4 (G03, G05) and Phase 5 (G07, G08), docs/GREAT-ASSETS-PLAN.md 3.5 and 3.9.
    "padding": {"simple": False, "help": {"meaning": "Extra painted space around each piece of the texture.",
                                          "why": "Stops thin dark lines appearing at seams when the model is far away.",
                                          "technical": "UV island padding and edge dilation, in texels"}},
    "rebake": {"simple": False, "help": {"meaning": "Paint the colours and surface detail onto the cleaned-up model again, even when its shape did not change.",
                                         "why": "If it is painted onto a different shape, the shading looks wavy or faceted.",
                                         "technical": "Cycles selected-to-active bake (normal, AO, colour, metal, roughness) from the mesh stage model"}},
    "delight": {"simple": True, "help": {"meaning": "Shadows and highlights from the original picture that ended up in the model's colours.",
                                         "why": "They stay put when your game's sun moves, and crevices look twice as dark. Stylised looks keep them on purpose.",
                                         "technical": "Baked lighting in albedo; AO and up-normal guided delight pass"},
                "options": {"auto": "Automatic (by look)", "remove": "Remove them", "keep": "Keep them (part of the look)"}},
    "even_finish": {"simple": True, "help": {"meaning": "When the model is painted, shadows and uneven light are taken down in its colours (a design that is dark on purpose comes out lighter). It goes further than Remove painted-on shadows: it looks at the whole finished model, all the way round. Glow, surface detail and shape do not change. Automatic leaves the light in when Remove painted-on shadows is set to Keep them. Changing this cleans the model up again.",
                                             "why": "Light painted into the colours stays there in every scene and every pose. Even colours let your game's own lights do the shading.",
                                             "technical": "even_finish: eight renders of the base colour, read by Marigold V2 (on Qwen-Image-Edit 2511) and FLUX.2 Klein as guides only; a smooth gain on the texture's own pixels; the colour before is base_color_lit"}},
    "tint": {"simple": True, "help": {"meaning": "Makes the whole finished model's colours lighter (above 0) or darker (below 0). The pictures are not changed. Changing only this takes seconds and needs no graphics card.",
                                      "why": "A model can come out a little too dark or too light for your game's lighting; this evens it up without building it again.",
                                      "technical": "tint: one gain on the finished colour maps, last in the step, from the colours as painted"}},
    "face_detail": {"simple": True, "help": {"meaning": "Paint the face from the picture onto the model, so the eyes, brows and mouth are sharp and look like the picture.",
                                             "why": "The 3D builder makes up the face from one picture and blurs it; this puts the painted face back.",
                                             "technical": "Front render, painted head sharpened by Qwen-Image-Edit, fitted to the render, projected through the UVs; more texels for the face when it has too few"}},
    "face_strength": {"simple": False, "help": {"meaning": "How much of the painted face goes onto the model.",
                                                "why": "Lower it if the painted face looks pasted on; 1 uses all of it.",
                                                "technical": "Projection weight multiplier, 0 to 1"}},
    "face_density": {"simple": False, "help": {"meaning": "Face sharpness (texel density): how many texture pixels the face gets. Standard is an eighth of the texture's width; High is about 512 across the face, or as many as the picture has detail for.",
                                               "why": "More texels make the eyes and mouth crisp up close. Where the texture budget is 4096, High ships the colour texture at 4096; at 2048 and 1024 the face takes a larger share and the rest of the body gives up at most 12 percent of its sharpness.",
                                               "technical": "Face UV island scale and repack (max loss 12 percent), base colour at 4096 on 4096 budgets"},
                     "options": {"auto": "Automatic (by platform and picture)", "standard": "Standard", "high": "High"}},
    "face_closeup": {"simple": False, "help": {"meaning": "Close-up source (a larger picture of the face): when the face in the picture is small, the image model draws a close-up of the same head and the face is painted from it.",
                                               "why": "A small painted face has too few pixels to fill the texture. The close-up is used only if it is still the same face; otherwise the painting is used.",
                                               "technical": "Qwen-Image-Edit close-up at 1024 (drawn once more in the look's own words if the first drifts from the painting); each eye and the mouth found again by block matching at the painting's resolution and moved back if a little off; checked by likeness, eye, skin and hair colour, and skin texture (a photograph-like close-up is not used)"}},
    "hair_detail": {"simple": True, "help": {"meaning": "Gives the hair strands and clumps along the way it falls, darker roots and under-layers, lighter tips and, for painted looks, a soft highlight band.",
                                             "why": "The 3D builder makes hair as one flat-coloured shape; this makes it read as hair. Nothing is added to the shape. It stands back when hair cannot be told from skin or clothes.",
                                             "technical": "Hair mask by a colour vote over the model and the turnaround pictures; flow from oriented line filters or down from the crown; line integral convolution in 3D; strand height in the normal map; more texels for the hair in the face's relayout"}},
    "hair_strength": {"simple": False, "help": {"meaning": "How strongly the hair detail is painted: 1 is full, 0 changes nothing.",
                                                "why": "Lower it if the strands look too busy for your look.",
                                                "technical": "Blend weight of the colour, normal, roughness and metallic changes on the hair, 0 to 1"}},
    "hair_material": {"simple": False, "help": {"meaning": "Hair material (its own texture and shader): the hair gets a second material with its own texture, so it holds about three times the texels and, in Unity, a highlight that stretches across the strands.",
                                                "why": "Hair is what people look at up close. It costs one more draw call per character, so Automatic turns it on for PC and Showcase and leaves Phone with one material. It stays one material when the hair cannot be told from the skin or the clothes with confidence.",
                                                "technical": "Second material slot on the hair triangles (triangles across the hairline stay with the body), own UV layout and 1024 px maps (2048 on Showcase), flow map, KHR_materials_anisotropy in the GLB, VGAC/Hair Kajiya-Kay shader on the Unity built-in pipeline"},
                      "options": {"auto": "Automatic (PC and Showcase on, Phone off)", "on": "On", "off": "Off"}},
    "head_triangles": {"simple": False, "help": {"meaning": "When the model is shrunk to your platform's triangle budget, the head keeps about twice the triangles an even shrink would leave it, so the face and hair stay round; the body gives them up and the total stays inside the budget.",
                                                 "why": "Players look at the head first. Characters in the Low-poly and Retro 64 looks never get it. Left alone, it is off when The face matters is off.",
                                                 "technical": "Weighted decimation: the 3D step builds 2.5 times the target; Blender's Decimate (collapse) with an inverted vertex group on the top 13 percent of the height, then one rebake"}},
    "hand_triangles": {"simple": False, "help": {"meaning": "The head's weighted decimation, for the hands: they keep about three times the triangles an even shrink would leave them, so separate fingers survive the shrink.",
                                                 "why": "Fingers are thin, and an even shrink melts them back into mittens. Works only while Weighted decimation (more triangles on the head) is on; the total stays inside the budget.",
                                                 "technical": "Weighted decimation: the hands join the head's vertex group (blender/headweight.py hand_zones), hand gain 3.0 (vgac/headtris.py HAND_GAIN)"}},
    # The texture painted from the pictures (vgac/srcproject.py); empty means automatic, which the frontend shows as such.
    "source_project": {"simple": False, "help": {"meaning": "Paints your own picture's colours and detail onto the side of the model it shows, and the drawn views onto the other sides, so the model looks like the picture; adds about 2 minutes. Automatic does it for characters and creatures on smooth looks; turn it on to try it on other models, or off if it leaves patches.",
                                                 "why": "The 3D builder makes up its colours and they come out soft. Your own picture is used first, then the views drawn from it.",
                                                 "technical": "Picture fitted to a render by outline and optical flow, projected through the UVs with depth, edge and stretch limits (vgac/srcproject.py)"}},
    "face_closeup_guided": {"simple": False, "help": {"meaning": "With a face photo given with the new asset, the close-up is drawn with that face's features. A close-up added in step 4 is painted as it is, and guides a drawn one only when it cannot be lined up.",
                                                      "why": "A drawn close-up keeps the painting's pose, expression and light and takes the eyes, nose, mouth, skin and hair from your picture. Off draws no close-up from your picture: it is only lined up with the painted face. Without a face picture this changes nothing.",
                                                      "technical": "Qwen-Image-Edit with the painted crop as Picture 1 and the face picture as Picture 2; two tries, each checked like any close-up"}},
    "quarter_pictures": {"simple": False, "help": {"meaning": "Whether the two three-quarter pictures from step 2 are painted onto the model, the head included.",
                                                    "why": "They fill in the cheeks and the sides of the head. If the head shows a second ear or a seam on the cheek, try it off: the front, side and back pictures still paint the model.",
                                                    "technical": "Leaves the quarter and quarter2 cut-outs out of the picture projection and the face pass's side views"}},
    "hero_face_upscaler": {"simple": False, "help": {"meaning": "Which upscale model enlarges the painted head for Hero Face on a photo look: photo or art.",
                                                     "why": "The photo model keeps skin and fine detail of a photograph; the art model keeps the flat, painted edges of a stylised face. Choose by the picture of the finished face.",
                                                     "technical": "photo: 4xRealWebPhoto_v4_dat2 (UPSCALE_PHOTO_MODEL); art: RealESRGAN_x2plus (UPSCALE_ART_MODEL). Only used with Hero Face on a photo look."}},
    "face_sides": {"simple": False, "help": {"meaning": "Paints the sides of the face from the side views of step 2, where the front picture cannot reach.",
                                             "why": "It hides the seam where the front painting ends on the cheek. Turn it off if it leaves smudges by the ears or the neck; the front of the face is unchanged either way.",
                                             "technical": "Second projections from the quarter and side cut-outs, only where the front painted little"}},
    "part_legs": {"simple": False, "help": {"meaning": "Where the 3D build joined the legs together low down (a strand between the shoes), the legs are split so each moves on its own.",
                                            "why": "Joined legs drag each other along when the character walks and stretch the shoes. A tabard or cape between the legs is left whole.",
                                            "technical": "Spring-bone pass (springs.py): separates leg weights below the knee when the legs share vertices near the feet"}},
    "head_sway": {"simple": False, "help": {"meaning": "Chooses which parts on the head may sway: only hair (and a headscarf, ribbon or veil named in the description), everything that hangs, or nothing on the head, so the head and hair stay still.",
                                            "why": "A hat brim, hood or helmet should move with the head, so Automatic only lets hair sway. Pick Everything that hangs to get the older behaviour.",
                                            "technical": "head_sway auto | hair | all; selects which head-attached meshes get spring-bone chains"}},
    "arm_pose": {"simple": True, "help": {"meaning": "How far the arms hang from the sides in the walk, the stand still and the turns.",
                                          "why": "Close tucks the arms in toward the body, Open holds them a little further out. Relaxed suits most characters. The character itself is not changed, only how it moves.",
                                          "technical": "arm_pose close | relaxed | open; the built-in idle, walk, run and turn drop each upper arm to a target from straight down (Relaxed 24, 23, 35 and 22 degrees; Close 8 less, Open 10 more), never closer than 10 degrees or into the hips"},
                 "options": {"close": "Close", "relaxed": "Relaxed", "open": "Open"}},
    "hand_pose": {"simple": True, "help": {"meaning": "How the hands hold themselves in the moves: a gentle relaxed curl, a looser fist, or flat open hands.",
                                           "why": "Relaxed suits most characters. Open is the old flat hand. Attacks still close the hand into a grip whatever this is set to. The character itself is not changed, only how it moves.",
                                           "technical": "hand_pose open | relaxed | fist; procanim --hand-pose. Relaxed bends each finger's joints by 12, 16 and 10 degrees (first, middle, last) times a finger factor (index 0.75, middle 0.9, ring 1.0, little 1.1; thumb 0.6), wrist 6 degrees; fist 50, 65 and 35 degrees; the attack grip blends to 50, 60 and 35 over the strike (a steeper grip put the ring and little fingertips through the palm on m1). Hands with no finger bones (one-lump hands) are not curled"},
                                           "options": {"open": "Open", "relaxed": "Relaxed", "fist": "Loose fist"}},
    "finger_curl": {"simple": True, "help": {"meaning": "How far the chosen hand shape curls the fingers. 0 keeps them straight, 1 is as designed, up to 1.5.",
                                             "why": "Turn it down for a calmer hand or up for a more curled one.",
                                             "technical": "finger_curl 0 to 1.5; procanim --finger-curl scales every hand-shape angle"}},
    "neutral_pose": {"simple": True, "help": {"meaning": "Adds one still frame of the arms at rest, a clip named Neutral pose.",
                                              "why": "A pose to hold or blend from, at the same arm angle as the stand still (the Arm pose setting applies). Off unless wanted.",
                                              "technical": "Adds procanim --neutral-pose: one key holding the idle arm angle (gait.arm_hold_deg, idle), exported as a clip named Neutral pose; humanoids only"}},
    "sprite_frames": {"simple": False, "help": {"meaning": "How many pictures each move gets in the 2D sprite sheet.",
                                                "why": "More frames look smoother but make a bigger sheet; 8 is a good start for a walk or an attack.",
                                                "technical": "Frames per clip rendered into sprite_sheet and sprite_atlas (1 to 64)"}},
    "pbr_fix": {"simple": False, "help": {"meaning": "Keep colours, metal and shine inside the range real materials have.",
                                          "why": "Colours outside it look flat, chalky or glowing under modern game lighting.",
                                          "technical": "PBR validation: albedo 30 to 240 sRGB, metallic near 0 or 1, roughness above 0"}},
    # Recipes (reference.recipe, data/addons.yaml).
    "addons": {"simple": False, "help": {"meaning": "LoRAs (style add-ons): small trained files that load on top of the image model and push it toward a look.",
                                         "why": "Your style already switches on the ones it needs. Turn one up, down or off here; required ones stay on.",
                                         "technical": "LoRA chain (LoraLoaderModelOnly after the model loader), strengths from data/addons.yaml"},
               "options": {"off": "Off", "subtle": "Subtle", "normal": "Normal", "strong": "Strong"}},
    # The person's own LoRAs for the picture-edit uses (docs/PLAN-qwen-edit-loras-2026-11-18.md). Each use has its own choice.
    "edit_addons": {"simple": False, "help": {"meaning": "Your own LoRAs for this redraw: picture-edit LoRAs you added, loaded after the built-in edit LoRA.",
                                              "why": "Only this redraw uses them; a later redraw starts again from the ones you set to start on in Your library. Check the picture after you choose one.",
                                              "technical": "Your LoRAs (stage edit) chained after the Lightning LoRA on the edit graph (qwen_edit.add_personal_loras)"},
                    "options": {"off": "Off", "subtle": "Subtle", "normal": "Normal", "strong": "Strong"}},
    "view_addons": {"simple": False, "help": {"meaning": "Your own LoRAs for the side views: picture-edit LoRAs you added, loaded after the built-in views LoRA.",
                                              "why": "A LoRA can stop the views turning correctly or change the look. Check the views after you choose one; a changed choice redraws every view.",
                                              "technical": "Your LoRAs (stage edit) chained after the views LoRA on the angle, sheet and camera graphs; recorded per view as loras"},
                    "options": {"off": "Off", "subtle": "Subtle", "normal": "Normal", "strong": "Strong"}},
    "pose_addons": {"simple": False, "help": {"meaning": "Your own LoRAs for the pose redraw only: the step that poses the picture before the 3D build.",
                                              "why": "The posed picture feeds the 3D build, so a LoRA here can change the body the 3D model is made from.",
                                              "technical": "Your LoRAs (stage edit) on the pose redraw's edit graph; the built-in views LoRA is not loaded there"},
                    "options": {"off": "Off", "subtle": "Subtle", "normal": "Normal", "strong": "Strong"}},
    "face_addons": {"simple": False, "help": {"meaning": "Your own LoRAs for the face close-up only. The sharpening redraw takes none.",
                                              "why": "They change how the close-up face is drawn. The same-face check still decides whether the close-up is used.",
                                              "technical": "Your LoRAs (stage edit) on the face close-up's edit or compose graph (stages/face_detail.py draw_tries)"},
                    "options": {"off": "Off", "subtle": "Subtle", "normal": "Normal", "strong": "Strong"}},
    "shading": {"simple": False, "help": {"meaning": "Whether the surface looks smooth and rounded or cut into flat faces.",
                                          "why": "Automatic follows your style: flat faces for low-poly, smooth for the rest.",
                                          "technical": "Smooth: auto-smooth at the crease angle; flat: per-face normals (split vertices)"},
                "options": {"auto": "Automatic (by look)", "smooth": "Smooth", "flat": "Flat faces"}},
    "pose_recipe": {"simple": False, "help": {"meaning": "Which wording the pose request uses: the standard A-pose, or an A-pose with the palms turned down and the eyes drawn clearly.",
                                              "why": "Change it only when the standard pose gives hands or eyes that are hard to read. It changes the wording and nothing else.",
                                              "technical": "pose_recipe: pose_block_for in stages/concept.py picks the standard or palms_down pose text"},
                    "options": {"standard": "Standard A-pose", "palms_down": "Palms-down A-pose, clear eyes"}},
    "front_face_priority": {"simple": False, "help": {"meaning": "Keeps the front picture in charge of the face, across the eyes, nose and cheeks, so the three-quarter views only add the ears and side hair.",
                                                      "why": "Use it when a face drawn well from the front gets changed by the side views. Off by default: a hand-over this low has creased a cheek before.",
                                                      "technical": "front_face_priority: passed to the picture fit in srcproject.py, which keeps the front picture dominant on the central face"}},
    "head_front_limits": {"simple": False, "help": {"meaning": "Keeps the painted head inside the head and the painted front close to head-on, so the shoulders keep their own colour and armour plates are not painted twice. On by default for humanoids.",
                                                    "why": "Use it when the shoulders of a humanoid take on the head picture's colour or plates show doubled. Turn it off if a head or front picture should paint further than that.",
                                                    "technical": "head_front_limits: srcproject.limit_head_front, applied in paint before the views are composed"}},
    "body_from_model": {"simple": False, "help": {"meaning": "Redraws the finished model from six sides and takes the body's materials from those drawings, keeping the fine detail of your pictures where they agree with the model. The head is not changed. On by default for humanoids.",
                                                  "why": "Use it when a humanoid shows doubled armour plates or one material painted onto another. It needs a graphics card and adds several minutes; turn it off to keep your pictures' own paint on the body.",
                                                  "technical": "body_from_model: bodybake.run in stages/prep.py, after the painter and before the face pass"}},
    "head_bake": {"simple": False, "help": {"meaning": "Draws the head again from seven close-up views of your model and paints the result back on. On by default for humanoids.",
                                            "why": "Use it when the face looks doubled or the hair changes colour from side to back. It needs a graphics card and takes several minutes. It is skipped when hair hangs over the face, and the painted head stays. Turn it off for a quicker clean-up.",
                                            "technical": "head_bake: headbake.run, after the picture paint and before the face pass; checked on eyes, mouth and outline"}},
    "hires_redraws": {"simple": False, "help": {"meaning": "Redraws the body and head pictures larger, for a sharper texture. A trial, off by default.",
                                                 "why": "Helps when fine detail on the body or face looks soft. Each redraw takes about twice as long and uses more graphics memory.",
                                                 "technical": "hires_redraws: bodybake and headbake redraw at modelviews.HIRES_BODY_SIZE and HIRES_HEAD_SIZE"}},
    "own_hair_piece": {"simple": False, "help": {"meaning": "Takes the character's own hair from a haired build, refines its shape and colour, and mounts it as a separate see-through hair piece on the bald model. On by default for humanoids.",
                                                  "why": "When hair crosses the face, painting the character bald gives a clean face while the character's own hair sits over the head as its own piece. Skipped cleanly with a note if no haired build is found; turn it off to skip own-hair attachment.",
                                                  "technical": "own_hair_piece: ownhair.run_own_hair in stages/prep.py; registers hair_mesh, RGBA hair_base_color (alpha cutout), hair_normal, hair_roughness, hair_flow and scalp-lined base_color"}},
    "cutout_polish": {"simple": False, "help": {"meaning": "Fills small holes the cut-out left inside the figure and spreads its edge colour outward. A trial, off by default.",
                                                "why": "Helps when a cut-out leaves specks or pale fringes. Off because on a photo it can fill a real gap, such as an arm resting on a hip.",
                                                "technical": "cutout_polish: concept-step setting read in stages/base.py; fills interior holes and bleeds edge colour outward"}},
    "winding_fix": {"simple": False, "help": {"meaning": "Turns triangles that face inward back outward before the texture is baked. A trial, off by default.",
                                              "why": "Turn it on when parts of the model show dark or missing from the front. Off by default because it can flip thin one-sided parts such as capes, signs and hair cards.",
                                              "technical": "winding_fix: stages/prep.py flips triangles the build cameras see from behind before the bake; a failure never fails the clean-up"}},
    "surface_calm": {"simple": False, "help": {"meaning": "Smooths the front surface of a high-detail model before painting, so small ridges do not show up in the paint. Applies only at 40,000 triangles or more.",
                                               "why": "Small ridges from the 3D build can show as bumps in the painted look. Models under 40,000 triangles keep their sharp details, because the smoothing is skipped for them.",
                                               "technical": "surface_calm: front-weighted Taubin smoothing in stages/prep.py before the paint passes, gated at 40,000 triangles"}},
    "camera_seed": {"simple": False, "help": {"meaning": "When the picture is fitted to the 3D model, also tries the camera lens the 3D build used. A trial, off by default.",
                                              "why": "Can fit the picture to the model more closely when the build camera matches the picture. It adds one more lens to test, so the fit takes a little longer.",
                                              "technical": "camera_seed: srcproject.py adds the build camera's field of view to the lenses the picture paint tries"}},
    "hero_face_esrgan": {"simple": False, "help": {"meaning": "Enlarges the painted head up to four times with the upscale model instead of redrawing a close-up, so the face cannot drift.",
                                                   "why": "Use it when the painted face looks soft but a redrawn close-up keeps changing the face. Enlarging keeps your painted face as it is.",
                                                   "technical": "hero_face_esrgan: ESRGAN upscale of the painted head in stages/face_detail.py, only when the head source is a painting"}},
}

# Plain names of the LoRA strength steps (the LoRAs list in Advanced).
STRENGTH_LABELS = {"off": "Off", "subtle": "Subtle", "normal": "Normal", "strong": "Strong"}

# --- Check contract (docs/GREAT-ASSETS-PLAN.md 2.1) -------------------------------------------------------------
#
# Each entry: severity ("block" or "warn"); ok and fail, the sentence for each outcome (a format string, or a
# function of the check returning one); optional vars, a function of the check returning extra placeholder values;
# optional fix, a function of the check returning {"stage", "params"} or {"ui": ...} (None means no useful fix);
# optional fix_label (a string, or a function of the check returning one). Placeholders take a format spec: n (whole number with thousands separators), pct (ratio as a
# percentage), m (metres, two decimals at most), x (two decimals), list (comma separated), dims (joined with " x ").
# A placeholder the check does not have becomes an empty string; a value that is None prints as "?".
# This is the one source of check wording; frontend help.ts CHECK_TEXT is only the mock fallback.

DEFAULT_FIX_LABEL = "Fix automatically"


def _is_zero(c: dict[str, Any]) -> bool:
    try:
        return float(c.get("value") or 0) == 0
    except (TypeError, ValueError):
        return False


def _over(c: dict[str, Any]) -> dict[str, Any]:
    try:
        return {"over": float(c["value"]) - float(c["limit"])}
    except (KeyError, TypeError, ValueError):
        return {}


def _size_fix(c: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {"size_m": c.get("limit")}
    axis = (c.get("vars") or {}).get("size_axis")
    if axis:
        params["size_axis"] = axis
    return {"stage": "prep", "params": params}


FACING_UNSURE = ("The model may face the wrong way. Its outline looks almost the same from the front and from behind, its toes "
                 "could not be read because {toes_reason}, and the colours of the front and back pictures did not settle it either. "
                 "It was turned {value} degrees, keeping the side the 3D step built as its front. Look at the model from the front; "
                 "if the face is on the back of the head, turn it round.")
FACING_UNSURE_FLAT = ("The model may face the wrong way: the 3D step built it flat, like a card, so its front cannot be told from "
                      "its back. It was turned {value} degrees, keeping the side the 3D step built as its front. Look at the model "
                      "from the front; if the face is on the back, turn it round. A flat model may also be worth building again.")


FACING_OK = {
    "tests": ("The two ways of telling which way the model faces (its outline against the side pictures, and where its toes "
              "point) agree. It was turned {applied} degrees."),
    "colour": ("Its outline looks almost the same from the front and from behind, and its toes could not be read because "
               "{toes_reason}, but the colours of the front and back pictures confirm the side the 3D step built as its front. "
               "It was turned {value} degrees."),
    "colour_overruled": ("Its outline looks almost the same from the front and from behind, and its toes could not be read "
                         "because {toes_reason}, but the colours of the front and back pictures show the 3D step built it facing "
                         "backwards, so it was turned round: {value} degrees."),
    "chosen": "It was turned {value} degrees, as you chose.",
    "picture": ("Its outline looks the same from the front and from behind, so the step 1 picture placed it: the model "
                "matches that picture from one side much better than from the others. It was turned {value} degrees."),
}


def _facing_ok(c: dict[str, Any]) -> str:
    state = _var(c, "state") or "tests"
    text = FACING_OK.get(state, FACING_OK["tests"])
    if state == "chosen" and _var(c, "differs"):
        text += " The app's own tests would have turned it {decided} degrees."
    if state == "tests" and _var(c, "applied") is None:
        text = text.split(" It was turned")[0]
    return text


def _facing_fail(c: dict[str, Any]) -> str:
    if _var(c, "off"):
        return ("The model may face the wrong way: its outline against the side pictures says its front is {value} degrees "
                "from where it was left (turn it {decided} degrees; it was turned {applied}). Look at the model from the front "
                "and turn it if it is side-on or backwards.")
    if _var(c, "unsure"):
        return FACING_UNSURE_FLAT if _var(c, "flat") else FACING_UNSURE
    text = ("The model may face the wrong way: its outline against the side pictures says turn it {outline_turn} degrees, but "
            "its toes say {toes_turn} degrees, {value} degrees apart.")
    if _var(c, "by") and _var(c, "applied") is not None:
        text += " It went with the {by} and was turned {applied} degrees."
    return text + " Look at the model from the front; if the face is on the back of the head, turn it."


def _facing_fix(c: dict[str, Any]) -> dict[str, Any] | None:
    yaw = (c.get("vars") or {}).get("fix_yaw")
    if yaw is None:
        return None
    return {"stage": "prep", "params": {"face_yaw": int(yaw)}}


def _var(c: dict[str, Any], name: str) -> Any:
    return (c.get("vars") or {}).get(name)


def _no_skeleton_ok(c: dict[str, Any]) -> str:
    """The bones check with no skeleton. Declared moving parts are named as not rigged yet (WP-29), never as success."""
    moving = _var(c, "moving") or []
    if moving:
        names = ", ".join(str(m).replace("{", "{{").replace("}", "}}") for m in moving)  # the text is formatted later
        return (f"No skeleton yet. The parts you named to move ({names}) are not rigged, so they stay fixed in the game "
                "for now; moving them is planned work.")
    return "No skeleton, as intended for this kind of asset."


def _names(c: dict[str, Any], name: str) -> str:
    return ", ".join(str(m).replace("{", "{{").replace("}", "}}") for m in (_var(c, name) or []))  # formatted later


def _riding(c: dict[str, Any]) -> str:
    """collider_count: the hulls that ride on moving parts (WP-29), counted apart from the body's shapes."""
    n = int(_var(c, "moving") or 0)
    return f" Each moving part also has its own shape that moves with it ({n} in all)." if n else ""


def _left_out(c: dict[str, Any]) -> str:
    """The note for parts the app looked for by shape on its own and did not find."""
    if not _var(c, "searched"):
        return ""
    return (f"No piece was found by shape for: {_names(c, 'searched')}, so nothing was cut for it and that stays still. "
            "If the model does have it, click once on each piece in step 5, then press Make it move again.")


def _moving_ok(c: dict[str, Any]) -> str:
    """The moving_parts check passed (WP-29): every hinged, spinning and sliding part is cut free with its clips."""
    if not _var(c, "moved") and _var(c, "none_said"):
        return (f"Not looked for, because your description says the item has none: {_names(c, 'none_said')}. Nothing was cut. "
                "If a piece should move anyway, click once on it in step 5, then press Make it move again.")
    if not _var(c, "moved") and _var(c, "searched"):
        return _left_out(c)
    return " ".join(x for x in (f"The moving parts ({_names(c, 'moved')}) are cut free, each turning or sliding about its own pivot, "
                                "with open, close or spin clips.", _left_out(c)) if x)


def _moving_fail(c: dict[str, Any]) -> str:
    out = []
    if _var(c, "unplaced"):
        out.append(f"Mark these moving parts in step 5 (one click on each piece), then press Make it move again: {_names(c, 'unplaced')}. Until then they stay fixed in the game.")
    if _var(c, "not_found"):
        out.append(f"No piece was found at the points of: {_names(c, 'not_found')}, so they stay fixed.")
    if _var(c, "not_cut"):
        out.append(f"A point placed on a wheel cut nothing ({'; '.join(str(x) for x in _var(c, 'not_cut'))}). Move it onto the wheel's face, or take it off if there is no wheel.")
    out = out or ["The moving parts could not be cut free, so they stay fixed."]
    return " ".join(x for x in (*out, _left_out(c)) if x)


LIGHT_LEFT_WORDS = {  # lightfix.left_alone keys
    "black": "black and very dark colours (a shadow cannot be told from a dark colour there)",
    "hair": "the hair",
    "cast_shadows": "sharp shadow edges, such as under the nose, the chin and the arms",
    "limit": "the deepest shadows and brightest parts, which are moved one stop at most",
}


def _light_after_text(c: dict[str, Any], passed: bool) -> str:
    """baked_light measured after the pictures were painted on (vgac/lightfix.py): the light found across one material
    (value) and across the figure, how much more even the materials became when it was corrected, and what was left as
    it was. Braces are doubled: the text is filled as a template after this."""
    def stops(v: Any) -> str:
        return f"{float(v):.1f}" if v is not None else "?"

    found, whole = c.get("value"), _var(c, "whole")
    left = [LIGHT_LEFT_WORDS[k] for k in (_var(c, "left") or []) if k in LIGHT_LEFT_WORDS]
    left_text = (" Left as it was: " + ", ".join(left[:-1]) + (" and " if len(left) > 1 else "") + left[-1] + ".") if left else ""
    best = " Best fix: a picture taken in soft, even light."
    seen = (f"Light from the picture is painted into the colours: {stops(found)} stops across one material"
            + (f", {stops(whole)} across the figure" if whole is not None else "") + ". Your game's lights will shade it a second time.")
    if passed:
        text = f"No strong light from the picture in the colours ({stops(found)} stops across one material), so they were left as painted."
    elif _var(c, "removed"):
        evened = _var(c, "evened")
        part = f" by {round(100 * float(evened))}%" if evened is not None else ""
        text = (seen + f" The colours were evened out{part}, only where the texture and the measured light agree and one stop at "
                "most, so the character still reads as lit." + left_text + best
                + " The colours as painted are kept as base_color_lit.png in this version's files; to keep the picture's light, "
                "set Delight to Keep in Fine-tune and run clean-up again.")
    elif _var(c, "rejected"):
        text = seen + " A correction was tried and not kept, because it did not make the colours more even." + best
    else:
        text = seen + " Too little to remove safely, so the colours were left as painted." + best
    return text.replace("{", "{{").replace("}", "}}")


def _braces(text: str) -> str:
    """Text that is filled as a check template afterwards, with its braces doubled."""
    return text.replace("{", "{{").replace("}", "}}")


def _head_line(c: dict[str, Any]) -> str:
    """The clean-up step's line on the head's triangles after the weighted decimation (vars head_weighted,
    head_triangles, head_share, head_even; headtris.head_vars), or nothing."""
    if not _var(c, "head_weighted") or _var(c, "head_triangles") is None:
        return ""
    line = " The head has {head_triangles:n} of them"
    if _var(c, "head_share") is not None:
        line += " ({head_share:pct})"
    if _var(c, "head_even") is not None:
        line += "; an even spread would have left it {head_even:n}"
    return line + "."


def _atlas_fix(c: dict[str, Any]) -> dict[str, Any]:
    """Mirroring stacks the halves on one painted side: stop mirroring. Otherwise the layout came from the 3D builder:
    build it again."""
    if _var(c, "symmetric"):
        return {"stage": "prep", "params": {"symmetric": False}}
    return {"stage": "mesh", "params": {}}


def _padding_fix(c: dict[str, Any]) -> dict[str, Any] | None:
    try:
        return {"stage": "mesh", "params": {"padding": max(1, min(16, int(c.get("limit"))))}}
    except (TypeError, ValueError):
        return None


REDRAW_LABEL = "Draw it again, ready for 3D"


def _redraw_fix(c: dict[str, Any]) -> dict[str, Any] | None:
    """Run the concept refine on this version with the fixed redraw instruction (vars.redraw)."""
    instruction = _var(c, "redraw")
    if not instruction:
        return None
    return {"stage": "concept", "op": "refine", "instruction": instruction, "params": {}}


# Why a character's clean-up kept its painted eyes instead of setting separate ones (vgac/eyes.py).
EYES_SKIPPED = {
    "no_face": "No face was found to set eyes in, so the painted eyes were kept.",
    "no_eyes": "The eyes could not be found on the face, so the painted eyes were kept.",
    "closed": "The eyes in the picture are closed or hidden by the lids, so the painted eyes were kept.",
    "covered": "Something covers an eye, such as hair or glasses, so the painted eyes were kept.",
    "odd_shape": "The eyes did not have a usable shape, so the painted eyes were kept.",
    "no_room": "The texture had no room left for the eyes, so the painted eyes were kept.",
    "no_base_colour": "This 3D model has no painted colour map, so separate eyes could not be set in it.",
}
EYES_SKIPPED_OTHER = "Setting separate eyes did not work on this head, so the painted eyes were kept."


def eyes_skipped(reason: str) -> str:
    return EYES_SKIPPED.get(reason, EYES_SKIPPED_OTHER)


# Why Ultra Detail did not run (vgac/ultra_detail.py skip): the warning the person reads, from metrics.ultra_detail.
ULTRA_DETAIL_SKIPPED = {
    "not_installed": "Ultra Detail was not run: its model files are not installed (System, extra downloads). The normal map "
                     "comes from the 3D model as before.",
    "no_normal_map": "Ultra Detail was not run: this look ships no normal map, so the extra detail has nowhere to go.",
    "no_maps": "Ultra Detail was not run: the 3D model has no texture maps to bake onto.",
    "no_picture": "Ultra Detail was not run: there is no front picture to guide it.",
    "no_card": "Ultra Detail was not run: no graphics card with 10 GB or more was free to run it. The normal map comes from "
               "the 3D model as before.",
    "no_node": "Ultra Detail was not run: the graphics card's ComfyUI has not loaded its node. Update the node pack (System) "
               "and restart ComfyUI.",
    "failed": "Ultra Detail failed, so the normal map comes from the 3D model as before.",
    "no_output": "Ultra Detail finished without a sculpt, so the normal map comes from the 3D model as before.",
}
ULTRA_DETAIL_SKIPPED_OTHER = "Ultra Detail was not run, so the normal map comes from the 3D model as before."


def ultra_detail_skipped(reason: str) -> str:
    return ULTRA_DETAIL_SKIPPED.get(reason, ULTRA_DETAIL_SKIPPED_OTHER)


# Why the Direct3D-V3 base colour did not run (vgac/d3d_albedo.py skip): the note the person reads, from metrics.d3d_albedo.
D3D_ALBEDO_SKIPPED = {
    "not_installed": "The Direct3D-V3 base colour was not made: its model files are not installed (System, extra downloads). "
                     "The colours are the clean-up's own.",
    "no_base_colour": "The Direct3D-V3 base colour was not made: the model has no colour map to replace.",
    "flat_look": "The Direct3D-V3 base colour was not made: this look paints one flat colour per face.",
    "no_picture": "The Direct3D-V3 base colour was not made: there is no cut-out front picture to guide it.",
    "no_card": "The Direct3D-V3 base colour was not made: no graphics card with 10 GB or more was free to run it. The colours "
               "are the clean-up's own.",
    "no_node": "The Direct3D-V3 base colour was not made: the graphics card's ComfyUI has not loaded its node. Update the node "
               "pack (System) and restart ComfyUI.",
    "failed": "The Direct3D-V3 base colour failed, so the colours are the clean-up's own.",
    "no_output": "The Direct3D-V3 base colour finished without a picture, so the colours are the clean-up's own.",
}
D3D_ALBEDO_SKIPPED_OTHER = "The Direct3D-V3 base colour was not made, so the colours are the clean-up's own."


def d3d_albedo_skipped(reason: str) -> str:
    return D3D_ALBEDO_SKIPPED.get(reason, D3D_ALBEDO_SKIPPED_OTHER)



def _avatar_ok(c: dict[str, Any]) -> str:
    """The humanoid check's sentence: the moves on the character in Unity, its own and the shared clip file's."""
    v = c.get("vars") or {}
    if v.get("own") is None:
        return f"Unity recognised the skeleton as a person, so its {c.get('value')} human moves work on this character."
    if not v.get("shared"):
        return f"Unity recognised the skeleton as a person: its {v['own']} own moves all play on it."
    return (f"Unity recognised the skeleton as a person: its {v['own']} own moves and the {v['shared']} shared moves "
            "in the clip file all play on it. Moves from the other animation pack can be added one at a time under Moves.")

CHECK_GUIDE: dict[str, dict[str, Any]] = {
    "triangle_budget": {
        "severity": "block",
        # With the recipe's own target (vars recipe, look): a low-poly model is measured against its look, not the platform.
        # The 3D step's model with room for the head (vars head_room, headtris) is measured against its own target, which
        # is over the platform's budget on purpose; the clean-up step's sentence adds the head's share (vars head_weighted).
        "ok": lambda c: ("Your model's body has {value:n} triangles, inside the {limit:n} left for it after {hair_allowance:n} of your platform's "
                         "limit of {platform_triangles:n} are kept for the library hairstyle."
                         if _var(c, "hair_allowance") is not None and _var(c, "platform_triangles") is not None else
                         "Your full model has {value:n} triangles, more than your platform's limit of {platform_triangles:n} on purpose: Clean up for the game "
                         "brings it back to the limit with weighted decimation (more triangles on the head)."
                         if _var(c, "head_room") else
                         "Your full model has {value:n} triangles, inside the {limit:n} this shape needs to keep its look (the {look} look alone asks for {target:n}; your platform would allow up to {platform_triangles:n})."
                         if _var(c, "floor") else
                         "Your full model has {value:n} triangles, inside the {look} look's limit of {limit:n} (your platform would allow up to {platform_triangles:n})."
                         if _var(c, "recipe") else "Your full model has {value:n} triangles (the flat pieces it is made of), inside your platform's limit of {limit:n}.") + _head_line(c),
        "fail": lambda c: ("Your model's body has {value:n} triangles, {over:n} more than the {limit:n} left for it after {hair_allowance:n} of your "
                           "platform's limit of {platform_triangles:n} are kept for the library hairstyle."
                           if _var(c, "hair_allowance") is not None and _var(c, "platform_triangles") is not None else
                           "Your full model has {value:n} triangles, {over:n} more than the 3D step's limit of {limit:n} (which already leaves room for the head)."
                           if _var(c, "head_room") else
                           "Your full model has {value:n} triangles, {over:n} more than the {look} look's limit of {limit:n}, so it looks less chunky than it should."
                           if _var(c, "recipe") else
                           "Your full model has {value:n} triangles (the flat pieces it is made of), {over:n} more than your platform's limit of {limit:n}; it would run slower than it should."),
        "vars": _over,
        "fix": lambda c: {"stage": "prep", "params": {}},
        "fix_label": "Shrink to the budget",
    },
    # Hunyuan3D builds no clean-up at step 3: its raw count is a note (always passes); prep judges the reduced mesh.
    "hy3d_raw_triangles": {
        "severity": "warn",
        "ok": "Hunyuan3D made {value:n} triangles. Clean up reduces them to the {limit:n} your look allows, so this is not a problem yet.",
        "fail": "Hunyuan3D made {value:n} triangles. Clean up reduces them to the {limit:n} your look allows.",
    },
    "manifold": {
        "severity": "warn",
        "ok": lambda c: "The surface has no overlapping or broken edges." if _is_zero(c)
        else "The surface has {value:n} broken or overlapping edges, few enough to be harmless.",
        "fail": "The surface has {value:n} broken or overlapping edges; more than {limit:n} can show as holes or shading errors.",
    },
    "watertight": {
        "severity": "warn",
        "ok": lambda c: "The surface is closed with no holes." if _is_zero(c)
        else "The surface has {value:n} open edges, few enough to be harmless.",
        "fail": "The surface has {value:n} open edges, so it may show small holes. Harmless for most game uses.",
    },
    # Step 3 geometry (vgac/meshgeom.py): measured in Blender after joining the texture-seam duplicates. Warn only; whether an
    # automatic build stops on it (decision D23: never); on buildings the 3D step builds again first (meshgeom.REBUILD_ROUTES).
    "model_whole": {
        "severity": "warn",
        "ok": "The 3D model is whole: no torn surface, folded edges, bent walls or loose pieces beyond what a {route_words} normally has.",
        "fail": lambda c: ("The 3D model looks damaged, like torn paper or melted wax: {problem_list}. The app built it again {rebuilds} more "
                           "time(s) with new random draws and kept the least damaged, and it is still damaged. A picture with the texture on "
                           "can hide this, so look at the grey views under the model."
                           if (_var(c, "rebuilds") or 0) > 0 else
                           "The 3D model looks damaged, like torn paper or melted wax: {problem_list}. A picture with the texture on can hide this, so look at "
                           "the grey views under the model."),
        # Scenery built with the rebuild off is the case seen: it comes out torn and the rebuild on made it whole. Every other
        # case gets the new-draw button from fixnotes.EXTRA_FIXES.
        "fix": lambda c: ({"stage": "mesh", "params": {"seed": None, "remesh": True}}
                          if _var(c, "route") == "buildings" and _var(c, "rebuild") is False else None),
        "fix_label": "Build the 3D model again with Remesh on",
    },
    # Step 3, buildings (vgac/meshgeom.py see_through_check): the inside seen through small holes. Warn only.
    "see_through": {
        "severity": "warn",
        "ok": "No holes that show the inside of the model were found.",
        "fail": ("There seem to be small see-through holes in the walls or roof: {value:pct} of what is seen from outside is the "
                 "inside of the model. Turn the model and look from every side."),
    },
    # A note, never a fault (quality.NOTE_CHECKS): a vehicle that should only float still stands on wheels (stages/mesh.py
    # measure_wheels). Written only at 2 wheels or more; wheels that stand on pads are not seen, so a pass proves nothing.
    "wheels_left": {
        "severity": "warn",
        "ok": "No wheels were found on this floating vehicle.",
        "fail": "The app found {value:n} wheels on this vehicle, which should float.",
    },
    "degenerate_faces": {
        "severity": "warn",
        "ok": "No triangles are squashed flat.",
        "fail": "{value:n} triangles are squashed flat; engines ignore them, but they are untidy.",
    },
    "size_m": {
        "severity": "warn",
        "ok": lambda c: "The model is {value:m} m {axis_word}, as intended." + _size_was(c),
        "fail": lambda c: "The model is {value:m} m {axis_word}; it should be {limit:m} m." + _size_was(c),
        "fix": _size_fix,
        "fix_label": "Set the size",
    },
    "skin_not_metal": {
        "severity": "warn",
        "ok": lambda c: ("The 3D builder marked the whole character as metal, skin, clothes and hair included. That was set back to plain "
                         "skin and cloth; small metal pieces such as jewellery and glasses keep their metal."
                         if _var(c, "blanket") else
                         "The 3D builder marked {before:pct} of the skin of the head as metal. It was set back to plain skin."
                         if (_as_float(_var(c, "before")) or 0) >= 0.05 else
                         "The skin is plain skin, not metal."
                         + (" (Only the head and neck were checked, because the description names armour or metal.)"
                            if _var(c, "head_only") else "")),
        "fail": ("{value:pct} of the skin-coloured surface is still marked metal, on small separate pieces (a bracelet or a pendant "
                 "would be). If any of it is skin, it will shine like metal in game lights."),
    },
    "face_finder": {
        "severity": "warn",
        "ok": "The eyes and mouth were found on the processor.",
        "fail": ("The eyes and mouth could not be found on the processor ({reason}), so the head was painted the older way: the "
                 "three-quarter views did not paint the face. Install the mediapipe package and the face landmarker model (setup), "
                 "then run the clean-up again."),
    },
    "sign_backs_shown": {
        "severity": "warn",
        "ok": "Flattening the signs left no surface showing its back.",
        "fail": ("Flattening a sign or panel left parts of the surface facing the wrong way. They can show as black marks. "
                 "Look at the signs closely, or keep an earlier version."),
    },
    "picture_projection": {
        "severity": "warn",
        "vars": lambda c: {"reason": _var(c, "reason") or "no reason was recorded"},
        "ok": lambda c: ("The picture's own colours were painted onto the model ({share:pct} of its surface)." if _var(c, "share")
                         else "The picture's own colours were painted onto the model."),
        "fail": ("The picture was not painted onto the model, because {reason}. The model keeps the 3D builder's own colours, which "
                 "are softer and look less like the picture. To get the picture's colours: redraw the front view in step 2 as a "
                 "straight, full-length view in the same pose as the model, or build the 3D model again from a clearer front "
                 "picture. Or keep it as it is."),
    },
    # The picture painting's neck hand-over (srcproject.neck_checks), warn only.
    "neck_join": {
        "severity": "warn",
        "ok": "The neck passes from the face's painting to the body's over {value} cm, so no line shows across it.",
        "fail": ("The neck passes from the face's painting to the body's within {value} cm, at one height all round (it should "
                 "take at least {limit} cm), so a line or band may show across the neck and the hair beside it."),
    },
    "facing_tests": {
        "severity": "warn",
        "ok": _facing_ok,
        "fail": _facing_fail,
        "fix_label": lambda c: "Turn it round" if _var(c, "unsure") else "Turn it to face forward",
        "vars": lambda c: {"outline_turn": _var(c, "outline_turn") if _var(c, "outline_turn") is not None else "?",
                           "toes_turn": _var(c, "toes_turn") if _var(c, "toes_turn") is not None else "?"},
        "fix": _facing_fix,
    },
    "uv_set": {
        "severity": "warn",
        "ok": lambda c: "The model has one texture layout." if c.get("value") == 1 else "The model has {value:n} texture layouts.",
        "fail": "The model has no texture layout, so its textures cannot be placed.",
    },
    "lod_count": {
        "severity": "block",
        "ok": "{value:n} detail levels were made.",
        "fail": "{value:n} detail levels were made; {limit:n} expected. The detail-level chain is missing a step.",
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the detail levels again",
    },
    "collider_present": {
        "severity": "block",
        "ok": "A collision shape is present.",
        "fail": "No collision shape was made, so things would pass straight through the asset.",
        "fix": lambda c: {"stage": "export", "params": {"collider": "hull"}},
        "fix_label": "Add a collision shape",
    },
    "collider_vertices": {
        "severity": "warn",
        "ok": "The collision shape has {value:n} points, inside the limit of {limit:n}.",
        "fail": lambda c: "There is no collision shape to measure." if _is_zero(c)
        else "The collision shape has {value:n} points, more than the {limit:n} we aim for; it still works but costs a little.",
    },
    "bones": {
        "severity": "block",
        "ok": lambda c: _no_skeleton_ok(c) if c.get("limit") == 0 else "The skeleton has {value:n} bones.",
        "fail": lambda c: "The model has {value:n} bones, but this kind of asset should have none." if c.get("limit") == 0
        else "No skeleton was found in the rigged model.",
    },
    "moving_parts": {
        "severity": "warn",
        "ok": _moving_ok,
        "fail": _moving_fail,
    },
    "wheels_found": {
        "severity": "warn",
        "ok": lambda c: "One wheel is cut free to spin." if c.get("value") == 1 else "{value:n} wheels are cut free to spin.",
        "fail": lambda c: ("This vehicle runs on wheels, but none were found, so none will spin. Click once on each wheel in step 5, then press Make it move again."
                           if not c.get("value") else
                           "Only one wheel was found. Look at it in step 5: if others are missing, click once on each of them there, "
                           "then press Make it move again."
                           if _var(c, "single") else
                           f"A wheel may have been missed here: {_names(c, 'alone')}. If there is a wheel there, click once on it in step 5, "
                           "then press Make it move again. The wheels already found are kept."),
    },
    "wheel_part": {
        "severity": "warn",
        "ok": "Its wheels are among its moving parts.",
        "fail": lambda c: ("This vehicle moves on wheels, but no wheel is among its moving parts, so none was looked for and none will spin. "
                           'To add them, press Change beside "How it moves", '
                           + ("untick everything and save, then press Change again, " if _var(c, "answered") else "")
                           + "tick Wheels (or Rails) and save, then press Make it move again. If the wheels should stay still, leave it as it is."),
    },
    "moving_cut": {
        "severity": "warn",
        "ok": "The moving parts are cut free.",
        "fail": lambda c: "The moving-part cut did not finish ({reason}), so the parts stay fixed for now. Press Make it move again to retry.".format(
            reason=str(_var(c, "reason") or "no reason was given").replace("{", "{{").replace("}", "}}")),
    },
    "single_root": {
        "severity": "warn",
        "ok": "The skeleton starts from one root bone.",
        "fail": "The skeleton has {value:n} root bones; most engines expect one.",
    },
    "weight_coverage": {
        "severity": "warn",
        "ok": "{value:pct} of the surface follows the bones.",
        "fail": "Only {value:pct} of the surface follows the bones; it needs {limit:pct}. The rest would stay behind when it moves.",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Attach the loose surface",
    },
    "hitbox_cover": {
        "severity": "warn",
        # Both faults on one skeleton (rig.hitbox_checks, vars both): one item. Bigger and smaller would undo each other, so
        # the one fix is a re-fit with the normal setting; the sentence does not promise that it will fix it (the check re-measures).
        # A part of the body with no box of its own reads as cover 0%: the check cannot tell a head from a shin by share alone.
        "ok": "{n} hit boxes cover {cover} of the body and follow the skeleton.",
        "fail": lambda c: ("No hit box covers {parts}, so hits there would pass through the body."
                           if _var(c, "parts") else
                           "The hit boxes are the wrong size in places: they cover only {cover} of the body (0% means a part has no box), so some hits "
                           "would pass through, and some boxes stick out {times} times the body's size, so other hits would land in thin air."
                           if _var(c, "both") else
                           "A part of the body has no hit box, or its boxes miss much of it, so hits there would pass through. "
                           "Cover is {cover} (0% means a part has no box at all)."),
        # A missing part is fixed by fitting every part again (hitbox_regions cleared), not by growing the boxes.
        "fix": lambda c: ({"stage": "rig", "params": {"hitbox_regions": []}} if _var(c, "parts")
                          else {"stage": "rig", "params": {"hitbox_fit": "normal"}} if _var(c, "both")
                          else {"stage": "rig", "params": {"hitbox_fit": "loose"}}),
        "fix_label": lambda c: ("Add the missing hit boxes" if _var(c, "parts")
                                else "Fit the hit boxes again" if _var(c, "both") else "Make the hit boxes bigger"),
    },
    "hitbox_overreach": {
        "severity": "warn",
        "ok": "The hit boxes stay close to the body.",
        "fail": "The hit boxes stick out well past the body ({times} times its size), so hits would land in thin air.",
        "fix": lambda c: {"stage": "rig", "params": {"hitbox_fit": "snug"}},
        "fix_label": "Make the hit boxes smaller",
    },
    "hitbox_fit": {
        "severity": "warn",
        "ok": "Hit boxes were fitted to the skeleton.",
        "fail": "We could not fit hit boxes on this skeleton; it still has its body shape for moving.",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Try again",
    },
    # Spring bones (vgac/springs.py, blender/springs.py), checked in rig: what sways, or why nothing does. Passes when
    # the pass stood back with its reason; fails softly on an error, a looping move that jumps at its seam or a part
    # that passes into the body.
    "springs": {
        "severity": "warn",
        "ok": lambda c: ("No spring bones (small extra bones that sway on their own) were added: {why}"
                         + ("" if (_var(c, "why") or "").endswith(".") else ".") + (" {left_alone}" if _var(c, "left_alone") else "")
                         if _var(c, "skipped") else
                         "Spring bones (small extra bones that sway on their own): {what} sway"
                         + ("" if _var(c, "plural") else "s") + " when the character moves, on {value:n} added bones. "
                         "The sway is baked into every move, and looping moves still join up without a jump."
                         + (" {left_alone}" if _var(c, "left_alone") else "")),
        "fail": lambda c: {
            "error": "Spring bones (small extra bones that sway on their own) were not added: something went wrong on the way.",
            "seam": "Spring bones were added to {what}, but a looping move jumps by {seam_cm} cm where it starts again.",
            "into_body": "Spring bones were added to {what}, but in some moves it passes {deep_cm} cm into the body.",
        }.get(_var(c, "problem") or _var(c, "reason") or "", "The spring bones did not come out as they should."),
        "fix": lambda c: {"stage": "rig", "params": {"springs": True}},
        "fix_label": "Make the spring bones again",
    },
    # The hand-off's side: the files carry the chains, springs.json, and Unity put the spring script on the prefab.
    "springs_shipped": {
        "severity": "warn",
        "ok": lambda c: ("The files carry the spring bones: {value:n} chain" + ("" if c.get("value") == 1 else "s")
                         + " with the sway baked into the moves in the FBX and every GLB, and springs.json for other engines"
                         + (". In Unity the prefab has the spring script, so the chains sway in the shared moves too" if _var(c, "unity") else "")
                         + "."),
        "fail": lambda c: ("The spring bones were made at the rig step, but the files that ship do not carry them"
                           + (" ({problem})" if _var(c, "problem") else "") + "."),
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    "max_influences": {
        "severity": "warn",
        "ok": "Each surface point follows at most {value:n} bones.",
        "fail": "Some surface points follow {value:n} bones; the limit is {limit:n}, so engines may bend them differently.",
    },
    "weights_normalised": {
        "severity": "warn",
        "ok": "All skin weights add up correctly.",
        "fail": "{value:n} surface points have bone weights that do not add up, which can stretch oddly when animated.",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Balance the weights",
    },
    "clips": {
        "severity": "warn",
        "ok": "Animations: {value:list}.",
        "fail": "Some animations are missing: {missing:list}.",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Make the moves again",
    },
    "library_clips": {
        "severity": "warn",
        "ok": "{count:n} moves come from the app's move library.",
        "fail": "The library moves could not be put on this skeleton, so it uses the built-in moves. {reason}",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Make the moves again",
    },
    # Humanoid whose clip library is not on this PC (rig.library_missing_of). No button: the library has to come back first.
    "library_missing": {
        "severity": "warn",
        "ok": "The shared animation library is on this PC.",
        "fail": "The shared animation library is not on this PC, so the extra library moves are not made and the character has only the built-in moves until it is back.",
    },
    # "Add a move" (moves.py): the moves the person added from the library or their own file.
    "added_moves": {
        "severity": "warn",
        "ok": "The {value:n} moves you added are on the character.",
        "fail": "Some moves you added could not be made: {missing:list}. {reason}",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Make the moves again",
    },
    "legs_moved": {
        "severity": "warn",
        "ok": "All {value:n} legs move in the walk.",
        "fail": "Only {value:n} of {limit:n} legs move in the walk.",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Make the moves again",
    },
    "wings_found": {
        "severity": "warn",
        "ok": "Both wings were found, so it can fly and glide.",
        "fail": "We could not find the wings in the skeleton, so it walks but cannot fly.",
    },
    "silhouette_iou": {
        "severity": "warn",
        "ok": "The model outline matches the drawing ({value:pct}).",
        "fail": "The model outline only matches the drawing {value:pct}; it needs {limit:pct}.",
    },
    "unity_import": {
        "severity": "warn",
        "ok": "Unity imported the asset without errors.",
        "fail": "Unity could not import the asset.",
    },
    "unity_humanoid_avatar": {
        "severity": "warn",
        "ok": lambda c: _avatar_ok(c),
        "fail": "Unity could not read the skeleton as a person, so the shared animations are missing; it still has its own moves.",
        "fix": lambda c: {"stage": "rig", "params": {"template": "mixamo"}},
        "fix_label": "Rig the standard skeleton again",
    },
    "materials_connected": {
        "severity": "warn",
        "ok": lambda c: ("Unity uses all the surface textures: colour, shadows, metal and shine (this look has no surface bumps)."
                         if _var(c, "no_bumps") else "Unity uses all the surface textures: colour, bumps, shadows, metal and shine."),
        "fail": "Unity is missing the {missing} texture, so the surface will look {effect}.",
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    "textures_full_size": {
        "severity": "warn",
        "ok": "Unity imports every texture at its full size (the largest is {file_px} px).",
        "fail": "Unity imports the {texture} texture at {import_px} px, smaller than the file's {file_px} px, so it looks softer in the game.",
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    "clips_loop": {
        "severity": "block",
        "ok": "Idle and walk loop smoothly.",
        "fail": "The {value} animation does not loop, so it would stop after one cycle.",
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    "clips_face_forward": {
        # Unity hand-off (VgacImport Version 16): the body's heading while each move the controller plays runs,
        # against the prefab's forward; the moves were once imported facing backwards (docs/KNOWN-FAULTS-RESEARCH.md 5).
        "severity": "warn",
        "ok": lambda c: ("Every move faces the character's forward in Unity; the furthest any turns is {value} degrees"
                         + (" ({clip})." if _var(c, "clip") else ".")),
        "fail": lambda c: (("The {role} move ({clip})" if _var(c, "role") else ("The {clip} move" if _var(c, "clip") else "A move"))
                           + " plays with the body turned {value} degrees away from the character's forward"
                           + (" (to its {side})" if _var(c, "side") else "")
                           + (", and {others} more moves are turned too" if _var(c, "others") else "")
                           + ", so in a game the character would face the wrong way while it plays."),
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    "placement_exact": {
        "severity": "warn",
        "ok": "Hit boxes and attachment points sit exactly where they were fitted.",
        "fail": "Hit boxes or attachment points landed {cm} cm away from where they were fitted, so hits and held items would look off.",
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    "grip_found": {
        "severity": "warn",
        "ok": lambda c: "The hand holds the {label} by its handle" + (" ({method})." if (c.get("vars") or {}).get("method") else "."),
        "fail": "We guessed where the hand holds the {label}; check it in the preview under Add an item and move it if it looks wrong.",
    },
    "item_clear_of_body": {
        "severity": "warn",
        "ok": lambda c: ("The {label} " + ("{stays}" if (c.get("vars") or {}).get("stays") else "stays")
                         + " clear of the body in every move we checked ({clips})."),
        "fail": lambda c: (("{pct}% of the {label} is inside the body during {clip} (up to {cm} cm in). "
                            if _var(c, "by") == "share" else "The {label} passes {cm} cm into the body during {clip}. ")
                           + ("{tried} " if _var(c, "tried") else "")
                           + "Move it under Add an item, or choose another place for it."),
        # A placement the person set by hand was not fitted: fitting it is the useful fix. One we already fitted is not
        # fitted again by a rebuild (it would find the same answer), so there is no button then.
        "fix": lambda c: None if _var(c, "fitted") else {"stage": "export", "params": {"fit_items": True}},
        "fix_label": "Fit it for me",
    },
    "item_above_ground": {
        "severity": "warn",
        "ok": "The {items} stay above the floor in every move we checked.",
        "fail": "The {label} dips {cm} cm below the floor during {clip}, so it would cut into the ground in a game. Move it under Add an item.",
    },
    "items_apart": {
        "severity": "warn",
        "ok": "The {items} never pass through each other in the moves we checked.",
        "fail": "The {a} passes {cm} cm into the {b} during {clip}. Move one of them under Add an item.",
    },
    "controller_ready": {
        "severity": "warn",
        "ok": "An animation controller switches between idle, walk and run by speed.",
        "fail": "No animation controller was built, so you would have to set one up in Unity.",
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    "rig_restore": {
        "severity": "warn",
        "ok": "The rigged model kept its textures and its size.",
        "fail": "The rigged model lost its textures or its size while the skeleton was fitted.",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Rig the skeleton again",
    },
    "seam_error": {
        "severity": "warn",
        "ok": "The texture repeats without a visible seam.",
        "fail": "The texture shows a seam where it repeats (edge difference {value:x}, limit {limit:x}).",
    },
    # Collision (G16, G35), emitted by the export stage with vars.
    "collider_triangles": {
        "severity": "warn",
        "ok": "Each collision shape has at most {value:n} triangles, inside Unity's limit of {limit:n}.",
        "fail": "The collision shape has {value:n} triangles; Unity would simplify it on its own and it may stop fitting.",
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Simplify the collision shape",
    },
    "collider_count": {
        "severity": "warn",
        "ok": lambda c: "{value:n} collision shape(s), inside the {limit:n} your platform allows." + _riding(c),
        "fail": lambda c: "The collision is {value:n} shapes, more than the {limit:n} we aim for on your platform; physics costs a little more each frame." + _riding(c),
        "fix": lambda c: {"stage": "export", "params": {"collider_max_parts": c.get("limit")}},
        "fix_label": "Use fewer shapes",
    },
    "openings_clear": {
        "severity": "warn",
        "ok": "Openings stay open: things can pass through doorways and gaps.",
        "fail": "The collision shape fills {value:n} opening(s), so players cannot pass through.",
        "fix": lambda c: {"stage": "export", "params": {"collider": "mesh" if (c.get("vars") or {}).get("category") == "environment" else "decompose"}},
        "fix_label": "Use several shapes",
    },
    # Phase 4 (G05, G03): checked in prep, where the final mesh and its maps are known. The plan lists bake_matches
    # under export; prep is where the re-bake happens, so the check lives there.
    "bake_matches": {
        "severity": "warn",
        "ok": "The surface detail was painted onto the final model.",
        "fail": "The surface detail was painted for an earlier copy of the model, so shading may look wavy.",
        "fix": lambda c: {"stage": "prep", "params": {"rebake": True}},
        "fix_label": "Paint the surface again",
    },
    # The 3D step's normal map with its green channel the right way up (vgac/normalfix.py), checked at the 3D step on
    # its own map and at the clean-up step on the map it baked from. The Fix rebuilds the step that measured it.
    "normal_map_upright": {
        "severity": "warn",
        "ok": "The normal map (bump texture) is the right way up, so the surface shades smoothly.",
        "fail": lambda c: ("The normal map (bump texture) is upside down, so the surface shows triangle-shaped facets and dark patches "
                           + ("under light. Cleaning up again bakes it the right way up." if _var(c, "stage") == "prep"
                              else "under light. Building the 3D model again writes it the right way up.")),
        "fix": lambda c: {"stage": "prep" if _var(c, "stage") == "prep" else "mesh", "params": {}},
        "fix_label": lambda c: "Clean up again" if _var(c, "stage") == "prep" else "Build the 3D model again",
    },
    # The 3D step's base colour against the picture (vgac/texcolour.py): the builder sometimes makes a near-black colour
    # texture from a bright picture and is built again up to three times; this blocks only when even the closest build
    # is too dark. The Fix builds it again with a new seed.
    "texture_matches_picture": {
        "severity": "block",
        "ok": lambda c: ("The first build's base colour (the colour texture) came out too dark, so the 3D model was built again; "
                         "build {kept_try:n} of {tries:n} keeps {value:pct} of the picture's brightness."
                         if _var(c, "rebuilt") else
                         "The base colour (the colour texture) keeps {value:pct} of the picture's brightness."),
        "fail": lambda c: ("The base colour (the colour texture) came out much darker than the picture: {value:pct} of its brightness, "
                           "it needs {limit:pct}. "
                           + ("It was built {tries:n} times and this is the closest. " if _var(c, "rebuilt") else "")
                           + "Build the 3D model again, or use a picture with some soft light and shadow on the character."),
        "fix": lambda c: {"stage": "mesh", "params": {"seed": None}},
        "fix_label": "Build the 3D model again",
    },
    # Report-only (vgac/texfidelity.py): the model drawn flat from the picture's side against the picture. Severity warn,
    # so they show on the card and never block a run. No fix yet: sharper colour needs the picture projected onto the
    # model (docs/TEXTURE-FIDELITY-PLAN.md lane B).
    "texture_sharp": {
        "severity": "warn",
        "ok": "The model's colour texture keeps the detail its size allows ({value:x} of that detail).",
        "fail": "The model's colour texture is softer than its size allows: it keeps {value:x} of the detail it can hold, "
                "it should keep at least {limit:x}.",
    },
    "texture_colour_matches_picture": {
        "severity": "warn",
        "ok": "Seen from the picture's side, the model's colours match the picture (colour difference {value:x}).",
        "fail": "Seen from the picture's side, the model's colours differ from the picture (colour difference {value:x}, "
                "it should stay under {limit:x}). The model looks "
                "{tone} than the picture.",
        "vars": lambda c: {"tone": "lighter" if float((c.get("vars") or {}).get("delta_l") or 0) > 0 else "darker"},
    },
    "texture_speckle": {
        "severity": "warn",
        "ok": "The colour texture is calm: the colours inside small areas stay close together (hue scatter {value:pct}).",
        "fail": ("In small areas of the colour texture the colours jump between many different hues (hue scatter {value:pct}, it should "
                 "stay at most {limit:pct}), so the model may look speckled in rainbow colours."),
    },
    "texture_padding": {
        "severity": "warn",
        "ok": "Texture pieces (UV islands) have {value:n} px of space around them (UV padding), enough for distant views.",
        "fail": "Texture pieces (UV islands) have only {value:n} px of space (UV padding), so thin dark seams may show at a distance.",
        "fix": _padding_fix,
        "fix_label": "Add more space",
    },
    "atlas_used": {
        "severity": "warn",
        "ok": "The model uses {value:pct} of its texture (UV space usage).",
        "fail": "The model uses only {value:pct} of its texture (UV space usage), so it looks less sharp than it could.",
        "fix": _atlas_fix,
        "fix_label": "Paint the surface again",
    },
    # The face detail pass (stages/face_detail.py), checked in prep. It measures sharpness and how well the model's
    # face carries the fitted picture's features; it does not claim the face is the same person.
    "face_matches_picture": {
        "severity": "warn",
        "ok": lambda c: ("The face was painted from " + (_var(c, "source") or "the picture")
                         + ": its detail went from {before:n} to {value:n} (sharp from {limit:n})."
                         + (" The cheeks were also painted from {sides}." if _var(c, "sides") else "")
                         + ((" Your close-up of the face was not used: {closeup_not_used}." if _var(c, "closeup_own") else
                             " A close-up was drawn but not used: {closeup_not_used}.") if _var(c, "closeup_not_used") else "")
                         + (" Your close-up differs from the painting: {closeup_notes}." if _var(c, "closeup_notes") else "")
                         + (" {texels:n} texels (texture pixels) across the face." if _var(c, "texels") else "")
                         + (" {density_note}" if _var(c, "density_note") else "")),
        "fail": lambda c: ({
            "no_card": "The face was not painted from the picture: no graphics card that draws pictures was free.",
            "not_lined_up": "The face was not painted from the picture: the picture's face could not be lined up with the model's.",
            "poor_fit": ("The face was left as it was, not painted from the picture, because the picture could not be lined up with "
                         "the model's face well enough (fit {value:n} of 1, needs {limit:n}). Painting it anyway would have put the eyes "
                         "and mouth in the wrong place. Painting the face again will not change this: the same picture lines up the same way. "
                         "Building the 3D model again can give a face the picture fits, or use a clearer picture of the face looking "
                         "straight at the camera."),
            "error": "The face was not painted from the picture: something went wrong on the way.",
            "misplaced": ("The face was painted onto the wrong part of the head: the app could not find where the model's eyes are, "
                          "so the eyes kept the 3D step's blurred look. Painting the face again rarely helps; building the 3D model again usually does."),
            "blurry": "The face is still blurry after painting it from the picture (detail {value:n}, sharp from {limit:n}).",
            "off_picture": "The face was painted, but it follows the picture poorly (match {match:n} of 1).",
            "eye_colour": "The face was painted, but the eyes' colour differs from the picture's (by {eye_shift:n}, fine up to 8).",
            "eye_missing": "The face was painted, but {eye_words} {eye_verb} not: the picture shows the eye, the model still has the blurred smudge from the 3D step.",
            "eye_under_hair": ("The face was painted, but {eye_words} {eye_verb} not: the model's hair covers that eye, although the picture shows it. "
                               "Painting the face again cannot change that; building the 3D model again can give hair that leaves the eye free."),
            "eye_blurry": "The face was painted, but {eye_words} came out blurry, much softer than the picture's.",
        }.get(_var(c, "reason") or "", "The face does not match the picture yet.")
            + (" It was painted from your own close-up, so cleaning up again gives the same face: replace or remove your "
               "close-up in step 4 to get a different one." if _var(c, "closeup_same") and _var(c, "reason") not in
               ("eye_under_hair", "misplaced", "poor_fit") else "")),
        "fix": lambda c: ({"stage": "mesh", "params": {}} if _var(c, "reason") in ("eye_under_hair", "misplaced", "poor_fit")
                          else {"stage": "prep", "params": {"face_detail": True, "face_seed": None, "face_closeup_seed": None, "face_closeup_seed_2": None}}),
        "fix_label": lambda c: ("Build the 3D model again" if _var(c, "reason") in ("eye_under_hair", "misplaced", "poor_fit")
                                else "Clean up again (same face)" if _var(c, "closeup_same") else "Paint the face again"),
    },
    # The person's face LoRA (face_addons) could not be checked on the card twice, so the close-up was not drawn with it
    # (stages/face_detail.py face_lora_checks). A warning only: the model itself is fine.
    "face_lora": {
        "severity": "warn",
        "ok": "Your face LoRA was used for the close-up.",
        "fail": "Your face LoRA was not used: the graphics engine did not answer. Run the clean-up again to try again.",
        "fix": lambda c: {"stage": "prep", "params": {"face_closeup": True}},
        "fix_label": lambda c: "Clean up again",
    },
    # The hair detail pass (stages/hair_detail.py), checked in prep. When the hair cannot be told from skin or clothes
    # the pass stands back and the check passes with the reason; it fails softly when something went wrong or when the
    # face's own measures moved.
    "hair_matches_picture": {
        "severity": "warn",
        "ok": lambda c: ("Hair detail (strands and shading painted on) was not added: {why}. The hair keeps its colours from the 3D step."
                         if _var(c, "skipped") else
                         "Hair detail (strands and shading painted on): strands, clumps, darker roots and lighter tips were painted along the hair"
                         + (", with a soft highlight band" if _var(c, "highlight") else "")
                         + ". Texels (texture pixels) on the hair: {before} per cm before, {after} now."
                         + (" {room_note}" if _var(c, "room_note") else "")),
        "fail": lambda c: {
            "error": "Hair detail (strands and shading painted on) was not added: something went wrong on the way.",
            "face_changed": "Hair detail was painted, but the face changed with it (its sharpness or the eyes' places moved). Paint the hair again with less strength.",
        }.get(_var(c, "reason") or "", "The hair detail did not come out as it should."),
        "fix": lambda c: {"stage": "prep", "params": {"hair_detail": True, **({"hair_strength": 0.5} if _var(c, "reason") == "face_changed" else {})}},
        "fix_label": "Paint the hair again",
    },
    # Hair as its own material (vgac/hairmat.py), checked in prep: humanoids whose hair pass ran, on PC and Showcase
    # budgets. Passes with the reason when the split was doubtful or not worth it (the hair stays in the body material).
    "hair_material": {
        "severity": "warn",
        "ok": lambda c: ("Hair material (its own texture and shader) was not used: {why}. The hair stays in the body material, "
                         "painted as before, and the character keeps one material."
                         if _var(c, "used") is False else
                         "Hair material (its own texture and shader): the hair has its own material"
                         + (" and a {tex} px texture" if _var(c, "tex") else "")
                         + ", with {value} texels (texture pixels) per cm on the hair against {limit} in the body texture. "
                         "It costs one more draw call per character."
                         + (" The rest of the body has {body} texels per cm ({body_before} before)." if _var(c, "body") and _var(c, "body_before") else "")),
        "fail": "Hair material (its own texture and shader) was not made: something went wrong on the way, so the hair stays in the body material.",
        "fix": lambda c: {"stage": "prep", "params": {"hair_material": "on"}},
        "fix_label": "Give the hair its own material again",
    },
    # The hand-off's side of it: the files that ship carry the second material.
    "hair_material_shipped": {
        "severity": "warn",
        "ok": lambda c: ("The hair ships with its own material: the GLB has {value} materials (body and hair) and the FBX two "
                         "material slots" + (" named {slots}" if _var(c, "slots") else "")
                         + (". Unity built the hair material with the {shader} shader" if _var(c, "shader") else "")
                         + ". One more draw call per character."),
        "fail": lambda c: ("The hair was meant to have its own material, but the files that ship have {value} material(s)"
                           + (" ({problem})" if _var(c, "problem") else "") + "."),
        "fix": lambda c: {"stage": "export", "params": {}},
        "fix_label": "Make the files again",
    },
    # G15 (plan 3.8): scenery on the grid, checked in prep.
    "grid_fit": {
        "severity": "warn",
        "ok": lambda c: ("The piece is {w:m} x {d:m} x {h:m} m and stands on its own, so it is not set on the {grid:m} m grid. "
                         "Choose a footprint or a grid size under Fine tune to set it on one."
                         if _var(c, "free") else
                         "The piece is {w:m} x {d:m} x {h:m} m, smaller than one {grid:m} m square, so it sits inside one square."
                         if _var(c, "small") else "The piece is {w:m} x {d:m} x {h:m} m and lines up with the {grid:m} m grid."),
        "fail": "The piece is {side:m} m {side_word}, between grid steps, so it leaves a gap next to other pieces.",
        "fix": lambda c: {"stage": "prep", "params": _var(c, "fix_params")} if _var(c, "fix_params") else None,
        "fix_label": "Snap to the grid",
    },
    "tiles_cleanly": {
        "severity": "warn",
        "ok": "Copies placed side by side meet without gaps.",
        "fail": "Copies placed side by side leave a gap or overlap of {value} cm.",
    },
    # Phase 5 (G07, G08).
    "baked_light": {
        "severity": "warn",
        "ok": lambda c: (_light_after_text(c, True) if _var(c, "after_painting")
                         else "Painted shading is kept on purpose for this look." if _var(c, "kept")
                         else "Painted-on shadows removed, so it reacts to your game's lights." if _var(c, "removed")
                         else "No painted-on shadows found in the colours."),
        "fail": lambda c: (_light_after_text(c, False) if _var(c, "after_painting")
                           else "The colours still carry shadows from the picture, so they will fight your game's lights."),
        # measured after painting: the fix turns the light pass off (Delight: Keep), only when it changed the colours
        "fix": lambda c: (({"stage": "prep", "params": {"delight": "keep"}} if _var(c, "removed") else None) if _var(c, "after_painting")
                          else None if _var(c, "removed") else {"stage": "prep", "params": {"delight": "remove"}}),
        "fix_label": lambda c: "Keep the picture's light" if _var(c, "after_painting") else "Remove painted-on shadows",
    },
    "albedo_range": {
        "severity": "warn",
        "ok": lambda c: ("Painted darks and lights are kept on purpose for this look." if _var(c, "kept")
                         else "No colour is crushed to pure black or blown to pure white."
                         + (f" {round(float(_var(c, 'dark')) * 100)}% of the colours are very dark, as in the picture; a game's light will shade them less."
                            if _var(c, "dark") is not None and float(_var(c, "dark")) >= 0.15 else "")),
        "fail": "{value:pct} of the colours are pure black or pure white, so nothing is left there for the game's light to shade and they may look flat or glow.",
    },
    "metal_mixed": {
        "severity": "warn",
        "ok": "Metal parts are clearly metal and the rest clearly not.",
        "fail": "{value:pct} of the surface is half metal, which looks dull and grey in game engines.",
        "fix": lambda c: None if _var(c, "pbr_fix_on") else {"stage": "prep", "params": {"pbr_fix": True}},
        "fix_label": "Make metal clearly metal",
    },
    # Recipes: the look a style asks for after the concept (fewer triangles, flat faces, small textures, no
    # surface bumps), checked in prep. Only for looks that change something.
    "look_applied": {
        "severity": "warn",
        "ok": lambda c: "{look} look applied: {value}." if _var(c, "look") else "Look applied: {value}.",
        "fail": lambda c: ("The {look} look is not fully applied: {problem}." if _var(c, "look") and _var(c, "problem")
                           else "The look is not fully applied to the model yet."),
        "fix": lambda c: {"stage": "prep", "params": {}},
        "fix_label": "Apply the look again",
    },
    # Start from your own images: readiness of any concept picture (readiness.concept_checks). The Fix runs the concept
    # refine on the version with the fixed redraw instruction built from the category's pose block.
    "one_subject": {
        "severity": "warn",
        "ok": "The picture shows one subject.",
        "fail": lambda c: ("We could not find a subject in the picture; the background may be too busy to cut out."
                           if _var(c, "empty") else
                           "The picture shows {value:n} separate things; the 3D step works best with one subject on its own."),
        "fix": _redraw_fix,
        "fix_label": REDRAW_LABEL,
    },
    "in_frame": {
        "severity": "warn",
        "ok": "The whole subject is in the picture, with space around it.",
        "fail": "The subject touches the {sides_text} edge of the picture, so part of it may be cut off and the 3D model would miss it.",
        "fix": _redraw_fix,
        "fix_label": REDRAW_LABEL,
    },
    "big_enough": {
        "severity": "warn",
        "ok": "The subject is {value:n} pixels {measure}, big enough for the 3D step.",
        "fail": "The subject is only {value:n} pixels {measure}; at least {limit:n} keeps the detail in the 3D model.",
        "fix": _redraw_fix,
        "fix_label": REDRAW_LABEL,
    },
    "detail_size": {
        "severity": "warn",
        "ok": "The subject is {value:n} pixels {measure}, the size the later steps are made for.",
        "fail": "The subject is {value:n} pixels {measure}. The pictures that make good models here are about 1 megapixel with the subject at least {limit:n} pixels {measure}; smaller, {soft} come out soft. Upscaling it to about {target:n} pixels adds the detail back.",
        "vars": lambda c: {"soft": (c.get("vars") or {}).get("soft") or "the face and small parts"},
        "fix": lambda c: {"stage": "concept", "op": "upscale", "params": {}},
        "fix_label": "Upscale it",
    },
    "arms_away": {
        "severity": "warn",
        "ok": "The arms stand away from the body, so the skeleton step can tell them apart.",
        "fail": "The arms are close to the body, so the hands may be hidden or holding something; the 3D model may join the arms to the sides and the skeleton step may not tell them apart. The redraw also opens the hands and removes held items.",
        "fix": _redraw_fix,
        "fix_label": REDRAW_LABEL,
    },
    # Hard light in a Realistic picture of a person (stages/concept.light_check): the darkest skin on the figure is far
    # darker than the brightest. A warning only; the Fix asks the picture editor for even light.
    "soft_light": {
        "severity": "warn",
        "ok": "The light on the person is soft and even, so the 3D model will not get painted-in shadows.",
        "fail": ("The picture has hard, high-contrast light: some of the skin sits in strong shadow while the rest is lit bright. "
                 "The 3D step paints that light into the character as if it were its colour, so half the face, the legs or the back "
                 "can come out nearly black, and no game lighting can lift it. A picture in flat, even light (soft studio or "
                 "cloudy-day light, no strong shadows) gives a character that looks right in any scene. You can carry on with this "
                 "picture. \"Draw it again in even light\" asks the picture editor to draw it again with the same person in flat light."),
        "fix": _redraw_fix,
        "fix_label": "Draw it again in even light",
    },
    # A picture combined from the person's own pictures (feature photos, stages/concept.compose_check): the clothes or the hair
    # colour drifted from the pictures. A warning only; the Fix combines the same pictures again.
    "compose_match": {
        "severity": "warn",
        "ok": "The clothes and the hair in the combined picture look like the ones in your pictures.",
        "fail": lambda c: ("The combined picture does not keep " + (_var(c, "changed") or "the clothes or the hair") + " from your pictures: "
                           "the colours came out clearly different. The 3D model is built from this picture, so the character would wear "
                           "or show what it draws, not what your pictures show. You can carry on with it. \"Combine them again\" "
                           "draws a new picture from the same pictures; if it keeps happening, describe the clothes and the hair "
                           "in the words box."),
        "fix": lambda c: {"stage": "concept", "op": "adjust", "params": {}},
        "fix_label": "Combine them again",
    },
    # Hair-friendly pictures (vgac/hairpic.py): hair over the eyes on a character's concept picture, found by colour.
    # The Fix runs the concept refine with vars.redraw, which asks the picture editor to move the hair off the face.
    "hair_off_eyes": {
        "severity": "warn",
        "ok": "Both eyes are clear of hair, so the face can be built and painted cleanly.",
        "fail": lambda c: ("Hair covers {side_text} ({value:pct} of the eye area). The 3D model turns hair over the face into a solid flap, and the face cannot be painted cleanly."
                           if _var(c, "side_text") else
                           "Hair covers the eyes ({value:pct} of the eye area). The 3D model turns hair over the face into a solid flap, and the face cannot be painted cleanly."),
        "fix": _redraw_fix,
        "fix_label": "Move the hair off the face",
    },
    # The face is drawn (vgac/hairpic.face_check): a close-up of the head read by the local vision model, for the looks
    # whose painter sometimes leaves the face empty or paints the figure from behind. The Fix asks the picture editor
    # to draw the face.
    "face_drawn": {
        "severity": "warn",
        "ok": "The face is drawn, with eyes, so the 3D model gets a face.",
        "fail": lambda c: ("The character {problem}, so the 3D model would have no face."
                           if _var(c, "problem") else
                           "The face has no eyes drawn, so the 3D model would have no face."),
        "fix": _redraw_fix,
        "fix_label": "Draw the face",
    },
    # Hair from the library (docs/HAIR-LIBRARY-PLAN.md section 7): the bald picture at Check all sides, the fit at the
    # 3D step (best style) and at Clean up (the style used), skin through and triangles at Clean up, the skeleton at
    # Make it move. All warn.
    "bald_picture": {
        "severity": "warn",
        "ok": lambda c: ("Bald picture (the character without hair, used to build the 3D model): only the hair was taken away, "
                         "and {value:pct} of the rest of the picture is unchanged."
                         + (" The first try changed too much, so it was drawn a second time." if _var(c, "rerolled") else "")),
        "fail": lambda c: {
            "face_changed": "Bald picture (the character without hair, used to build the 3D model): the face changed as well as the hair, "
                            "although {value:pct} of the rest of the picture is unchanged. The face is still painted from your own "
                            "picture, but the head of the 3D model may not match it.",
            "clothes_changed": "Bald picture (the character without hair, used to build the 3D model): the clothes changed as well as the hair "
                               "({value:pct} of the rest of the picture is unchanged, it needs {limit:pct}), so the 3D model would not match "
                               "your picture.",
            "no_hair_removed": "Bald picture (the character without hair, used to build the 3D model): the hair was not taken away, so the "
                               "library hairstyle would sit on top of the old hair.",
            "error": "Bald picture (the character without hair, used to build the 3D model): it could not be made, because something "
                     "went wrong on the way.",
        }.get(_var(c, "reason") or "", "Bald picture (the character without hair, used to build the 3D model): more than the hair "
                                       "changed ({value:pct} of the rest of the picture is unchanged, it needs {limit:pct}).")
        + (" It was drawn twice and this is the closer one." if _var(c, "rerolled") and _var(c, "reason") != "error" else ""),
        "fix": lambda c: {"stage": "turnaround", "params": {"bald_only": True, "bald_seed": None}},
        "fix_label": "Make the bald picture again",
    },
    # The other three-quarter view (stages/turnaround.py second_quarter_check): a character is painted from both of them.
    "second_quarter": {
        "severity": "warn",
        "ok": "Both three-quarter views are drawn, so both cheeks and flanks are painted from a picture.",
        "fail": lambda c: ("The far side of the face and body will be painted with less to go on: the second three-quarter view "
                           + ("was switched off" if _var(c, "switched_off") else "was not drawn for this version")
                           + ", so that side is painted from the full side view alone and may look flatter or blurrier."),
        "fix": lambda c: {"stage": "turnaround", "params": {"add_views": ["quarter2"], "second_quarter": True}},
        "fix_label": "Draw the other three-quarter view",
    },
    # Mark the body (bodymarks.py): the marks on the front and side pictures. Fails while a mark is unsure, a test between
    # the pictures fails, or a mark you moved is on a picture drawn again. A warning: autopilot stops on it only when
    # bodymarks.STOP_WHEN_UNSURE (or the version's body_marks_stop) is on (autopilot.STOP_AND_ASK).
    "body_marks": {
        "severity": "warn",
        "ok": lambda c: (_var(c, "done") or "You moved or checked the marks on the body." if _var(c, "state") == "edited"
                         else "The app placed the marks on the body (chin, shoulders, elbows, wrists, groin, knees, ankles) and is confident."),
        "fail": lambda c: "Please check the marks on the body (the dots that show where each joint is) under Mark the body: " + (_var(c, "words") or "some marks are unsure") + ".",
    },
    # The three-quarter view the 3D step builds from (stages/mesh.choose_build_view): fails only when both views lost the pose.
    "pose_held_build": {
        "severity": "warn",
        "ok": lambda c: _var(c, "words") or "The three-quarter view the model was built from has the arms and legs where they are in your picture.",
        "fail": lambda c: _var(c, "words") or "Both three-quarter views have the arms or legs in a different place from your picture, so the model can grow the arms into the body.",
        "fix": lambda c: {"stage": "turnaround", "params": {}},
        "fix_label": "Draw the side views again",
    },
    # A left or right view (vgac/side_agree.py): the same figure height as the front and back, and the feet at the same level.
    # UNTESTED ON A CARD: the limits were set on the processor (bakeoff/wp51a). The sentence is the check's own (vars words).
    "side_agree": {
        "severity": "warn",
        "ok": lambda c: _var(c, "words") or "The side view is the same height as the front and back, and its feet are at the same level.",
        "fail": lambda c: _var(c, "words") or "This side view does not match the front and back. Draw this view again.",
        "fix": lambda c: {"stage": "turnaround", "params": {}},
        "fix_label": "Draw the side views again",
    },
    # The person's picture's pose for the 3D build (vgac/buildpose.py; step 1 readiness and step 2): arms close to the
    # body, feet together or fists. The fix runs step 2 with the guarded pose redraw; never offered for designs it
    # would break (vars.offer). Braces doubled: the words are filled as a template.
    "pose_for_3d": {
        "severity": "warn",
        "ok": lambda c: _braces(_var(c, "words") or "The pose suits the 3D model: arms away from the body, feet apart, hands open."),
        "fail": lambda c: _braces(" ".join([_var(c, "words") or "The pose will join parts of the 3D model.",
                                            *((_var(c, "cautions") or []) if _var(c, "offer") else [])])),
        "fix": lambda c: {"stage": "turnaround", "params": {"pose_ready": True}} if _var(c, "offer") else None,
        "fix_label": "Open the pose, then redraw the side views (Pose for 3D first)",
    },
    # The guard after the pose redraw (buildpose.guard): refused redraws keep the person's picture; the fix keeps the
    # refused redraw anyway (vars.version: the step 2 version holding it).
    "pose_guard": {
        "severity": "warn",
        "ok": lambda c: _braces(_var(c, "words") or "The pose redraw kept your character."),
        "fail": lambda c: _braces(_var(c, "words") or "The pose redraw changed your character, so your own picture was used."),
        "fix": lambda c: ({"stage": "turnaround", "params": {"pose_ready": True, "pose_keep_refused": _var(c, "version")}}
                          if _var(c, "version") and not _var(c, "kept_anyway") else None),
        "fix_label": "Use the redraw anyway",
    },
    # The same guard after the two other redraws that could add or take off clothing (WP-09): the hand redraw before the
    # 3D build (vars.words says which picture is in use) and the whole-figure "Redraw it ready for 3D".
    "hand_guard": {
        "severity": "warn",
        "ok": lambda c: _braces(_var(c, "words") or "The hand redraw kept what your character wears."),
        "fail": lambda c: _braces(_var(c, "words") or "The hand redraw changed your character, so your own picture was used."),
    },
    "redraw_guard": {
        "severity": "warn",
        "ok": lambda c: _braces(_var(c, "words") or "The redraw kept what your character wears."),
        "fail": lambda c: _braces(_var(c, "words") or "The redraw changed what your character wears or its colours."),
    },
    "head_build": {
        "severity": "warn",
        "ok": lambda c: "The head was built on its own and joined to the body at the neck, so the face is much sharper.",
        "fail": lambda c: "The head built on its own did not fit, so the body's own head is used: {reason_words}.",
    },
    "hair_fit": {
        "severity": "warn",
        "ok": lambda c: ((("Hair from the library (ready-made hairstyles): \"{style_name}\" was fitted to the head"
                           + (", the style you picked" if _var(c, "picked") else ", the best match") + ". ")
                          if _var(c, "step") == "prep" and _var(c, "style_name") else
                          ("Hair from the library (ready-made hairstyles): {candidates:n} styles were tried on the bald model, and "
                           + ("\"{best_name}\"" if _var(c, "best_name") else "the best one") + " matches best. ")
                          if _var(c, "candidates") else "Hair from the library (ready-made hairstyles): ")
                         + "It follows the hair outline in the picture well (fit score {value:x}, good from {limit:x})."
                         + (" The description does not name a hairstyle, so the styles were ranked by outline alone; check them by eye."
                            if _var(c, "family_source") == "none" else "")),
        "fail": lambda c: (("Hair from the library (ready-made hairstyles): "
                            + ("\"{style_name}\"" if _var(c, "style_name") else "the hairstyle")
                            + " follows the hair outline in the picture poorly (fit score {value:x}, good from {limit:x}). "
                              "Choose another style, or use the hair built with the 3D model.")
                           if _var(c, "step") == "prep" else
                           ("Hair from the library (ready-made hairstyles): nothing in the library fits this picture well. "
                            + ("The closest, \"{best_name}\", has" if _var(c, "best_name") else "The closest style has")
                            + " a fit score of {value:x} (good from {limit:x}). Pick one by eye, or use the hair built with the "
                              "3D model.")),
        "fix": lambda c: {"stage": "mesh", "params": {"hair_source": "model"}},
        "fix_label": "Use the hair built with the 3D model",
    },
    "hair_skin_through": {
        "severity": "warn",
        "ok": lambda c: ("No skin shows through the library hairstyle. A scalp cap (a hair-coloured layer under the hair) sits under it."
                         if _is_zero(c) else
                         "The library hairstyle covers the head: {value:pct} of the scalp shows through, under the {limit:pct} limit. "
                         "A scalp cap (a hair-coloured layer under the hair) hides small gaps."),
        "fail": lambda c: ("Skin shows through the library hairstyle on {value:pct} of the scalp"
                           + (" (crown {crown:pct}, sides {sides:pct})" if _var(c, "crown") is not None and _var(c, "sides") is not None else "")
                           + ", more than {limit:pct}. Fitting it again with more cover pushes the hair out a little and thickens "
                             "the scalp cap (a hair-coloured layer under the hair)."),
        "fix": lambda c: {"stage": "prep", "params": {"hair_cover": "more"}},
        "fix_label": "Fit the hair again with more cover",
    },
    "hair_triangles": {
        "severity": "warn",
        "ok": lambda c: ("With the library hairstyle your full model has {value:n} triangles, inside your platform's limit of {limit:n}"
                         + (": {body:n} for the body and {hair:n} for the hair." if _var(c, "body") is not None and _var(c, "hair") is not None else ".")),
        "fail": lambda c: ("With the library hairstyle your full model has {value:n} triangles, {over:n} more than your platform's limit of {limit:n}" + ("; the hair alone has {hair:n}" if _var(c, "hair") is not None else "")
                           + ", so it would run slower than it should. Choose a lighter hairstyle."),
        "vars": _over,
        "fix": lambda c: {"stage": "mesh", "ui": "hair_picker", "params": {}},
        "fix_label": "Choose a lighter hairstyle",
    },
    "hair_bound": {
        "severity": "warn",
        "ok": lambda c: ("The library hairstyle follows the skeleton: it moves with the head, and "
                         + ("1 hanging part sways" if _as_float(_var(c, "groups_swaying")) == 1 else "{groups_swaying:n} hanging parts sway")
                         + " with spring bones (small extra bones that sway on their own)."
                         if (_as_float(_var(c, "groups_swaying")) or 0) > 0 else
                         "The library hairstyle follows the skeleton: it rests on the head, so it moves with the head."),
        "fail": "Only {value:pct} of the library hairstyle follows the skeleton, so the rest would stay behind when the character "
                "moves. Making the moves again joins all of it to the skeleton.",
        "fix": lambda c: {"stage": "rig", "params": {}},
        "fix_label": "Make the moves again",
    },
    # Material from a photo (readiness.photo_checks). No automatic fix: a better photo is the fix.
    "even_lighting": {
        "severity": "warn",
        "ok": "The light is even across the photo.",
        "fail": "One side of the photo is much brighter than the other ({value:pct} difference), so the repeating texture will show stripes of light and dark. Take it in even, cloudy-day light.",
    },
    "straight_on": {
        "severity": "warn",
        "ok": "The photo looks taken straight on.",
        "fail": "The detail is much finer on one side of the photo than the other, which usually means it was taken at an angle; the texture would look stretched. Take it straight on.",
    },
    # PL-131 triangle floor (prep): the surface error read from one descent of the reduction against the picture's pixel size.
    "triangle_floor": {
        "severity": "warn",
        "ok": "This shape keeps its look at the triangle count your look asks for.",
        "fail": lambda c: ("This shape needs about {floor:n} triangles to keep its look at the picture's detail, but your platform allows at most "
                           "{platform_max:n}, so Clean up kept {value:n} and some detail may look rough. Choose a platform with a bigger triangle "
                           "budget to keep more of it."
                           if _var(c, "state") == "over_max" else
                           "The {look} look asks for {target:n} triangles, but this shape needs about {floor:n} to keep its look at the picture's "
                           "detail, so Clean up kept {value:n}."),
    },
    # WP-16 outline check (prep): before and after the budget reduction, drawn as outlines from the sides and the top.
    "outline_kept": {
        "severity": "warn",
        "ok": "The model has the same outline after the clean-up as before it (the least alike view still overlaps {value:pct}).",
        "fail": lambda c: ("The clean-up changed the model's outline. Seen from the {view} view, the model after the clean-up overlaps only "
                           "{value:pct} of the outline it had before (it should be at least {limit:pct}), and the biggest patch that was "
                           "lost or filled in is {region:pct} of the outline (it should stay under {region_limit:pct}). A thin part may have "
                           "been squeezed away or a hole closed."
                           if _var(c, "view") and _var(c, "region") is not None and _var(c, "region_limit") is not None else
                           "The clean-up changed the model's outline: the model after the clean-up overlaps only {value:pct} of the outline "
                           "it had before (it should be at least {limit:pct}). A thin part may have been squeezed away or a hole closed."),
    },
}


# WP-86 and WP-92: warnings only, each with its measured number and limit in the sentence.
CHECK_GUIDE.update({
    "painted_share": {
        "severity": "warn",
        "ok": "The picture's colours were painted onto {value:pct} of the model's surface.",
        "fail": ("The picture's colours were painted onto only {value:pct} of the model's surface (it should be at least {limit:pct}), so "
                 "most of it keeps the 3D builder's softer colours."),
    },
    # A note, never a fault (quality.NOTE_CHECKS): written only when the finished-model pass was asked for and could not be made.
    "paint_even": {
        "severity": "warn",
        "ok": "The light was evened out in the colours.",
        "fail": "The light was not evened out, because {why}.",
        "vars": lambda c: {"why": _var(c, "why") or "something went wrong while the light was evened out"},
        "fix": lambda c: {"stage": "prep", "params": {"even_finish": True}},
        "fix_label": "Try again with the light evened out",
    },
    # A note, never a fault (quality.NOTE_CHECKS): Ultra Detail was asked for and did not run (vgac/ultra_detail.py checks).
    "ultra_detail": {
        "severity": "warn",
        "ok": "Ultra Detail ran: the normal map carries its extra detail.",
        "fail": "{why}",
        "vars": lambda c: {"why": _var(c, "why") or ULTRA_DETAIL_SKIPPED_OTHER},
    },
    # A note, never a fault (quality.NOTE_CHECKS): the Direct3D-V3 base colour was asked for and not made (vgac/d3d_albedo.py).
    "d3d_albedo": {
        "severity": "warn",
        "ok": "The base colour comes from Direct3D-V3.",
        "fail": "{why}",
        "vars": lambda c: {"why": _var(c, "why") or D3D_ALBEDO_SKIPPED_OTHER},
    },
    "uv_transfer_offset": {
        "severity": "warn",
        "ok": "The texture layout was copied across to the fitted model without moving any piece.",
        "fail": ("When the texture layout was copied across to the fitted model, some pieces came from a part {value:pct} of the model's size "
                 "away (it should be within {limit:pct}), so some texture may sit on the wrong part."),
    },
    "slivers": {
        "severity": "warn",
        "ok": "Few triangles are long and thin ({value:pct}).",
        "fail": ("{value:pct} of the triangles are long and thin slivers (it should be at most {limit:pct}); they shade badly and bend badly "
                 "when the model moves."),
    },
    "texel_density_spread": {
        "severity": "warn",
        "ok": "The texture is spread fairly evenly: the sharpest pieces carry {value:x} times the detail of the softest.",
        "fail": ("The sharpest texture pieces carry {value:x} times the detail of the softest (it should be at most {limit:x}), so some "
                 "parts will look blurry next to others."),
    },
    "flipped_shells": {
        "severity": "warn",
        "ok": "No separate piece of the surface faces inward.",
        "fail": ("{flipped:n} of {shells:n} separate pieces of the surface face inward, {value:pct} of the surface (it should be at most "
                 "{limit:pct}); in the game they may look missing or dark from the front."),
    },
    "eye_spikes": {
        "severity": "warn",
        "ok": "No flap stands out at the lids: the tallest thin one is {value:m} mm on a 1.75 m person.",
        "fail": ("Thin flaps stand out of the face round the eyes, up to {value:m} mm on a 1.75 m person (it should be at most {limit:m} mm); "
                 "they show as spikes on the lids when the model is lit from the side."),
    },
    # Step 4, characters (vgac/eyehair.py): a raised lock by an eye whose hair colour does not reach the scalp. Warn only.
    "hair_grows_from_skin": {
        "severity": "warn",
        "ok": "The hair by the eyes joins the rest of the hair.",
        "fail": ("Hair seems to grow out of the skin beside an eye: a lock stands out from the face there, but the colour round its root "
                 "is skin, so it does not join the rest of the hair (its size is {value:pct} of the area round the eyes; it should be at most {limit:pct}). "
                 "Look at the eyes from the front and from the side."),
    },
    # Step 4, characters (vgac/facedrift.py): the face read again after the finished-model even-light pass. Warn only.
    "face_after_light": {
        "severity": "warn",
        "ok": "Evening out the light left the face as it was.",
        "fail": lambda c: ({
            "softer": "Evening out the light made the face softer (its fine detail fell to {value:pct} of what it was; it should stay above {limit:pct}).",
            "recoloured": "Evening out the light changed the face's colour (by {value:n}; it should stay under {limit:n}).",
            "features": "Evening out the light changed the look of the face's features (they match what they were at {value:n} of 1; they should match at {limit:n} or more).",
        }.get(_var(c, "reason") or "", "Evening out the light changed the face.")
            + " Look at the face from the front."),
        "fix": lambda c: {"stage": "prep", "params": {"even_finish": False}},
        "fix_label": lambda c: "Clean up again without evening out the light",
    },
    "unreached_texels": {
        "severity": "warn",
        "ok": "The texture was filled everywhere it is used ({value:pct} left empty).",
        "fail": ("{value:pct} of the texture's used area was not reached when it was re-made (it should be at most {limit:pct}), so those "
                 "patches are empty, black or flat."),
    },
})


def _map_name(name: str) -> str:
    m = re.match(r"^texture_(.+)_(pow2|square|budget)$", name)
    return (m.group(1).replace("_", " ") + " texture") if m else "texture"


def _pattern_guide(name: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Entries for check ids that carry a number or a map name: lodN_ratio and texture_<map>_<kind>."""
    m = re.match(r"^lod(\d+)_ratio$", name)
    if m:
        return ({"severity": "warn", "ok": "Detail level {level} (LOD{level}) keeps {value:pct} of the triangles.",
                 "fail": "Detail level {level} (LOD{level}) keeps {value:pct} of the triangles; {limit:pct} expected."}, {"level": m.group(1)})
    m = re.match(r"^lod_outline_kept_LOD(\d+)$", name)
    if m:
        return ({"severity": "warn",
                 "ok": "Detail level {level} (LOD{level}) has the same outline as the full model (the least alike view still overlaps {value:pct}).",
                 "fail": ("Detail level {level} (LOD{level}) has lost part of its outline. Seen from the {view} view it overlaps only {value:pct} "
                          "of the full model's outline (it should be at least {limit:pct}), and the biggest patch lost or filled in is "
                          "{region:pct} of the outline (it should stay under {region_limit:pct}). A thin part or a hole may have been "
                          "squeezed away in this level.")}, {"level": m.group(1)})
    if name.startswith("texture_"):
        tmap = {"map": _map_name(name)}
        if name.endswith("_pow2"):
            return ({"severity": "warn", "ok": "The {map} is a power-of-two size.",
                     "fail": "The {map} is {value:dims} px; it must be a power of two."}, tmap)
        if name.endswith("_square"):
            return ({"severity": "warn", "ok": "The {map} is square.", "fail": "The {map} is {value:dims} px; it must be square."}, tmap)
        if name.endswith("_budget"):
            # With the recipe's own size (vars recipe, look): small textures are the look, not a shortfall.
            return ({"severity": "warn",
                     "ok": lambda c: ("The {map} is {value:n} px, the {look} look's size (your platform would allow {platform_texture:n} px)."
                                      if _var(c, "recipe") and _as_float(c.get("value")) == _as_float(c.get("limit"))
                                      else "The {map} is {value:n} px, within the {look} look's {limit:n} px." if _var(c, "recipe")
                                      else "The {map} is {value:n} px, within the {limit:n} px budget."),
                     "fail": lambda c: ("The {map} is {value:n} px; the {look} look uses {limit:n} px." if _var(c, "recipe")
                                        else "The {map} is {value:n} px; the platform allows {limit:n} px.")}, tmap)
    return None


def check_guide(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The guide entry for a check id and the placeholder values its id implies ({} and {} when unknown)."""
    g = CHECK_GUIDE.get(name)
    if g is not None:
        return g, {}
    return _pattern_guide(name) or ({}, {})


def _as_float(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _fmt_whole(x: Any) -> str:
    f = _as_float(x)
    if f is None:
        return str(x)
    return f"{round(f):,}" if abs(f - round(f)) < 1e-9 or abs(f) >= 100 else f"{f:,.2f}"


def _fmt_pct(x: Any) -> str:
    f = _as_float(x)
    if f is None:
        return str(x)
    p = f * 100
    return f"{round(p)}%" if abs(p - round(p)) < 0.05 else f"{p:.1f}%"


def _fmt_m(x: Any) -> str:
    f = _as_float(x)
    if f is None:
        return str(x)
    s = f"{f:.2f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def _fmt_list(x: Any, sep: str = ", ") -> str:
    if isinstance(x, (list, tuple)):
        return sep.join(str(v) for v in x)
    return str(x)


class _CheckFormatter(string.Formatter):
    """str.format with the specs above; a missing placeholder is an empty string, never an error."""

    def get_value(self, key: Any, args: Any, kwargs: dict[str, Any]) -> Any:
        if isinstance(key, int):
            return args[key] if key < len(args) else ""
        return kwargs.get(key, "")

    def format_field(self, value: Any, format_spec: str) -> str:
        if value is None:
            return "?"
        if isinstance(value, str) and value == "":
            return ""
        spec = format_spec.strip()
        if spec == "n":
            return _fmt_whole(value)
        if spec == "pct":
            return _fmt_pct(value)
        if spec == "m":
            return _fmt_m(value)
        if spec == "x":
            f = _as_float(value)
            return f"{f:.2f}" if f is not None else str(value)
        if spec == "list":
            return _fmt_list(value)
        if spec == "dims":
            return _fmt_list(value, " x ")
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, int):
            return f"{value:,}"
        if isinstance(value, float):
            return _fmt_whole(value) if abs(value - round(value)) < 1e-9 else _fmt_m(value)
        if isinstance(value, (list, tuple)):
            return _fmt_list(value)
        try:
            return super().format_field(value, spec)
        except (ValueError, TypeError):
            return str(value)


_FORMATTER = _CheckFormatter()


SIZE_READ_FROM = {"description": "read from your description", "object": "read from the object named in your description",
                  "category": "the usual size for this kind of asset"}


def _size_was(c: dict[str, Any]) -> str:
    """The line on a clean-up whose size is read differently from the one before it."""
    v = c.get("vars") or {}
    if v.get("was") is None:
        return ""
    return f" The size was {float(v['was']):g} m before, now {{limit:m}} m: {SIZE_READ_FROM.get(v.get('size_from'), 'worked out again')}."


def format_check_text(template: str, values: dict[str, Any]) -> str:
    """Fill a check sentence. Never raises: a broken template comes back as written."""
    try:
        return _FORMATTER.vformat(template, (), values)
    except (ValueError, IndexError, KeyError, AttributeError):
        return template


def refresh_check_wording(metrics: dict[str, Any]) -> dict[str, Any]:
    """The version's metrics with each stored check's sentence and fix button text in today's words. Only the words are
    taken from describe_check; the measured value, the verdict and the fix's settings stay as the version stored them, so
    a version made before a wording change reads like one made after it."""
    checks = metrics.get("checks") if isinstance(metrics, dict) else None
    if not isinstance(checks, list):
        return metrics
    out = []
    for c in checks:
        try:
            d = describe_check(c) if isinstance(c, dict) else c
            n = dict(c)
            if "help" in d and "help" in c:
                n["help"] = d["help"]
            if isinstance(c.get("fix"), dict) and isinstance(d.get("fix"), dict) and d["fix"].get("label"):
                n["fix"] = {**c["fix"], "label": d["fix"]["label"]}
            if c.get("fix_label") and d.get("fix_label"):
                n["fix_label"] = d["fix_label"]
            out.append(n)
        except Exception:  # noqa: BLE001
            out.append(c)
    return {**metrics, "checks": out}


def describe_check(c: dict[str, Any]) -> dict[str, Any]:
    """A check with its plain sentence: help is the ok or the fail sentence by outcome, filled from value, limit and the
    check's optional vars; severity from the guide; on a failed check with a fix, fix (with label) and fix_label."""
    name = c.get("name") or c.get("id") or ""
    g, implied = check_guide(name)
    out = dict(c)
    passed = bool(c.get("passed", c.get("ok", False)))
    if not g:
        out.setdefault("severity", "warn")
        if not passed and (c.get("vars") or {}).get("measured") is not False:
            fixnotes.annotate(out, name, None)
        return out
    out["severity"] = g.get("severity", "warn")
    values: dict[str, Any] = {**implied, **(c.get("vars") or {})}
    if "vars" in g:
        values.update(g["vars"](c) or {})
    values["value"] = c.get("value")
    values["limit"] = c.get("limit")
    template = g.get("ok" if passed else "fail")
    unmeasured = not passed and values.get("measured") is False
    if unmeasured:
        # A check that could not be measured says so, never a pass (quality.not_measured)
        template = "Not measured: {what} was not checked, because {why}."
        values.setdefault("what", "this")
        values.setdefault("why", "it could not be read")
    elif callable(template):
        template = template(c)
    if template:
        out["help"] = format_check_text(template, values)
    if not passed and "fix" in g and not unmeasured:
        fix = g["fix"](c)
        if fix:
            label = g.get("fix_label")
            label = (label(c) if callable(label) else label) or DEFAULT_FIX_LABEL
            out["fix"] = {**fix, "label": label}
            out["fix_label"] = label
    if not passed and not unmeasured:
        fixnotes.annotate(out, name, g)  # the honest label: a rerun says so, a check with no button says what to do
    return out


def grid_finish_line(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """The finish card's grid line for scenery (plan 2.4, 3.8 B), for finish_lines to place in the category slot:
    {id, text, state, term}, or None when the prep metrics have no grid."""
    m = metrics or {}
    if m.get("grid_m") is None:
        return None
    grid = format_check_text("{g:m}", {"g": m["grid_m"]})
    if m.get("grid_fit", True):
        return {"id": "grid", "text": f"Snaps to a {grid} m grid, pivot on the corner, ready for baked lighting.", "state": "ok", "term": "grid"}
    if m.get("grid_chosen") is False:
        return {"id": "grid", "text": "Stands on its own, pivot on the corner, ready for baked lighting; not set on a grid.",
                "state": "ok", "term": "grid"}
    return {"id": "grid", "text": f"Pivot on the corner and ready for baked lighting, but it does not fit the {grid} m grid yet.",
            "state": "warn", "term": "grid"}


# The tileable material category makes images only: these replace the stage estimates for it.
# A texture-only surface: the picture, then the surface maps and the tile (one run measured 1 min 46 s in all, F4/F13).
MATERIAL_ESTIMATES = {"concept": 50, "turnaround": 0, "mesh": 40, "prep": 5, "rig": 1, "export": 5}


def model_label_long(mid: str) -> str:
    """"Z-Image Turbo (fast painted look)": the models.yaml label plus its description."""
    desc = (reference.models().get(mid) or {}).get("description")
    label = reference.model_label(mid)
    return f"{label} ({desc})" if desc else label


def suggest(category: str, style: str, platform: str, categories: list[dict[str, Any]], styles: list[dict[str, Any]],
            platforms: list[dict[str, Any]], project_lock: dict[str, Any] | None = None) -> dict[str, Any]:
    from . import reference

    cat = next((c for c in categories if c["id"] == category), None) or {}
    sty = next((s for s in styles if s["id"] == style), None) or {}
    plat = next((p for p in platforms if p["id"] == platform), None) or {}
    model, why = reference.painter(reference.step1_lock(project_lock, style), style, platform)
    reasons = []
    if why == "project":
        reasons.append("it is the painter this project's look names")
    elif why == "showcase":
        reasons.append("a showcase target deserves the slower, higher-quality model")
    elif style == "painted":
        reasons.append("the fastest painted look at this size")
    elif style == "realistic_pbr":
        reasons.append("photoreal surfaces need the base model's detail")
    elif style == "clay":
        reasons.append("soft clay shapes come out well from the quick drafting model")
    else:
        reasons.append("a good general choice for this style")
    budgets = (cat.get("budgets") or {}).get(platform) or {}
    est = {s: STAGE_GUIDE[s]["estimate_seconds"] for s in STAGE_ORDER}
    if category == "material":
        est = {s: MATERIAL_ESTIMATES[s] for s in STAGE_ORDER}
    if platform in ("high", "max_detail"):
        est["mesh"] = 600
    if cat.get("rig_engine", "none") == "none":
        est["rig"] = 5
    try:
        rec = reference.recipe(style, category, platform)
        recipe_plain, recipe_notes = rec["plain"], list(rec.get("notes") or [])
        if rec["mesh"].get("upsample") == 1536 and category != "material":
            est["mesh"] = max(est["mesh"], 600)  # the finer 3D build is several times slower
    except KeyError:
        recipe_plain, recipe_notes = "", []
    total_min = max(1, round(sum(est.values()) / 60))
    return {"model": model, "model_label": model_label_long(model), "reason": "; ".join(reasons), "recipe_plain": recipe_plain,
            "recipe_notes": recipe_notes,
            "budgets": budgets, "estimates": est, "total_minutes": total_min,
            "platform_label": plat.get("plain_name") or plat.get("label") or platform,
            "category_label": cat.get("label") or category}


def stage_guide(stage_id: str) -> dict[str, Any]:
    return STAGE_GUIDE.get(stage_id, {})


def param_help(name: str) -> dict[str, Any]:
    return PARAM_HELP.get(name, {"simple": False, "help": {"meaning": name.replace("_", " "), "why": "", "technical": name}})


# --- A same-seed repeat whose card is not available (jobs.seed_pin, pipeline.submit; metrics.seed_card_note) ---

SEED_OTHER_CARD = ("The graphics card that made the version this repeats is turned off or cannot do this work now, so another card "
                   "made this one. A different card gives a different result from the same seed.")
BUILT_ON_LABEL = "Built on"


# --- Rigging with no card: a rig that needs a card fails at once when no card that is on can rig (pipeline.submit) ---

NO_RIG_CARD = ("No graphics card that is turned on can rig, so the rig step cannot start. Turn on a graphics card, "
               "then start the step again.")


# --- Your own LoRAs: a LoRA is used where it is, in one of the person's LoRA folders (user_addons.py, lora_folders.py) -----------


ADDON_NOT_LISTED = ("ComfyUI does not list that file, so it could not use it and the app did not keep it. If ComfyUI was already running when "
                    "the file arrived, restart ComfyUI and try again.")
ADDON_ENGINE_SILENT = ("The app could not ask ComfyUI which LoRAs it can use (it is not running or did not answer), so it did not accept the file. "
                       "Start ComfyUI, then choose the file again.")


def addon_placement_note(mode: str, *, file_missing: bool = False) -> str:
    """What the person is told about how a listed LoRA of theirs is kept, and whether anything is wrong with it."""
    if mode == "in_place":
        if file_missing:
            return ("The file is no longer where you chose it, so this LoRA is skipped until it is back. "
                    "Removing it from the list does not delete anything.")
        return "Used where it is, in one of your LoRA folders. The app never copies or moves it, and removing it from the list never deletes your file."
    return ""


# The project's own node pack (vgac-nodes) in a ComfyUI. The System page row and the setup card read these.
NODE_PACK = {
    "current": "The node pack vgac-nodes is up to date.",
    "label": "Node pack out of date",
    "detail": ("Your copy of the vgac-nodes node pack is an older version than this app. The newer nodes the 3D step needs are missing."),
    "fix": ("On the System page, open Find or use my ComfyUI. For VGAC's own ComfyUI press Update the node pack there; for a "
            "ComfyUI you linked, press Node packs, then Go ahead. The old files are backed up first; then restart ComfyUI."),
    "updated": "vgac-nodes was updated. Restart ComfyUI so it loads the new nodes.",
}


# Deleting an asset or a project while a step is queued or running would leave files behind and let the step keep
# writing into a folder being removed. The answer lists the busy steps; the dialog offers to stop them first.
DELETE_BUSY_ASSET = "This asset is still working. Deleting it stops its work first, and what that work has made so far is lost."
DELETE_BUSY_PROJECT = "This project is still working. Deleting it stops the work of its assets first, and what that work has made so far is lost."
DELETE_STILL_STOPPING = "It is still stopping. Nothing was deleted. Try again in a moment."
ASSET_GONE = "This asset was deleted, so nothing more can be started for it."


# A step 1 picture drawn from the person's one picture (vgac/partial.py, compose.draw, POST .../stages/concept/complete):
# refusals, job errors and the one stop of the automatic build.
PARTIAL_UNKNOWN = "That choice does not belong to this kind of asset."
PARTIAL_MATERIAL = "A repeating surface is made from your photo as it is, so there is nothing to complete."
PARTIAL_NOT_PART = ("This kind of asset cannot be drawn whole from part of a picture in the {look} look yet. Choose The whole "
                    "thing, or another look.")
PARTIAL_NOT_DRAWING = ("This kind of asset cannot be drawn from a sketch in the {look} look yet. Choose The whole thing, or "
                       "another look.")
PARTIAL_NOT_CHANGE = ("This kind of asset cannot be changed while it is made in the {look} look yet. Leave out what should be "
                      "different, and change step 1 before the 3D steps.")
PARTIAL_NO_NOUN = "Say in a few words what the whole thing is, so the missing part can be drawn."
PARTIAL_DETAILS_LONG = "Use at most 400 letters for what should be added or different."
PARTIAL_NO_PICTURE = "Add the picture the rest should be drawn from."
PARTIAL_WITH_PHOTOS = ("Feature photos cannot be used when step 1 is drawn from one picture. Take them out, or choose The whole "
                       "thing and leave out what should be different.")
PARTIAL_OTHER_VERSION = "Draw it again needs a step 1 picture of this asset."
PARTIAL_BUILD_RUNNING = "The automatic build is running. Stop it first, then draw the picture again."
PARTIAL_DRAWING_NOW = "Step 1 is being drawn already. Wait for it, or stop it first."
PARTIAL_OWN_MODEL = ("This asset is built on your own 3D model, so its first picture is not drawn again. To build a new model "
                     "from a new picture, use \"Just this step\" at step 1, then step 2, then step 3, and keep each result.")
PARTIAL_SEVERAL = ("This picture was combined from several of yours, so there is no one picture to finish. Use Combine your "
                   "pictures again.")
PARTIAL_OTHER_KIND = ("The answers this picture was drawn from were made for another kind of asset. Press Change the answers "
                      "and answer again.")
PARTIAL_NOTHING_ASKED = "Nothing is asked of this picture now. Press Change the answers."
PARTIAL_NO_FINE_TUNE = "Use Draw it again, Change the answers or Edit this drawing, under What it was drawn from."
PARTIAL_NOT_CUT = "The drawing could not be cut out. Draw it again."
PARTIAL_KIND_CHANGED = "The kind of asset changed since this was asked for. Draw it again."
STOP_PART = ("Step 1 drew the whole thing from your picture. Everything your picture does not show was made up, so compare "
             "the two before the 3D steps.")
STOP_CHANGE = "Step 1 changed your picture as you asked. Compare the two before the 3D steps."
STOP_DRAWING = ("Step 1 drew a finished, coloured picture from your drawing. Everything your drawing does not show was made "
                "up, so compare the two before the 3D steps.")
REDRAW_FAILED = "The new drawing did not finish, so your earlier one is still here."
AS_IT_IS_REASON = "Step 1 is now your picture as it is. Look at it, then continue."
DRAWN_BROKEN = "The drawing made from your picture did not finish. Press Draw it again, or Use my picture as it is."
