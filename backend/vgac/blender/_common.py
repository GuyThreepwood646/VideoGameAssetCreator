"""Helpers shared by the headless Blender scripts in this folder.

Each script loads it with:

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _common

Not a Blender add-on and not imported by the backend: it runs inside Blender's Python only.
"""
import os
import sys

import bpy


def image(path, colorspace, name=None):
    """Load an image file into Blender with the given colours space and optional datablock name."""
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    if name:
        img.name = name
    return img


def build_pbr_material(mat_name, tex_base="", tex_normal="", tex_orm="", alpha=False, tex_emit="", image_names=None):
    """Principled BSDF the glTF exporter reads: base colour, optional normal map, emission, and an ORM image whose G
    drives roughness, B metallic and R occlusion (through the 'glTF Material Output' group)."""
    have = [p for p in (tex_base, tex_normal, tex_orm, tex_emit) if p and os.path.isfile(p)]
    if not have:
        return None
    names = image_names or {}
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def tex_node(path, colorspace, key):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = image(path, colorspace, names.get(key))
        return t

    if tex_base and os.path.isfile(tex_base):
        t = tex_node(tex_base, "sRGB", "base_color")
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha:  # library hair cards: the texture's alpha cuts the cards out (the GLB gets alphaMode MASK)
            nt.links.new(t.outputs["Alpha"], bsdf.inputs["Alpha"])
    if tex_normal and os.path.isfile(tex_normal):
        t = tex_node(tex_normal, "Non-Color", "normal")
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if tex_emit and os.path.isfile(tex_emit):
        t = tex_node(tex_emit, "sRGB", "emission")
        nt.links.new(t.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
    if tex_orm and os.path.isfile(tex_orm):
        t = tex_node(tex_orm, "Non-Color", "orm")
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(t.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        group = bpy.data.node_groups.get("glTF Material Output")
        if group is None:
            group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
            group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        g = nt.nodes.new("ShaderNodeGroup")
        g.node_tree = group
        nt.links.new(sep.outputs["Red"], g.inputs["Occlusion"])
    return mat


def import_glb(path):
    """glTF import without the bone display-shape helper object the importer otherwise adds for skins."""
    try:
        bpy.ops.import_scene.gltf(filepath=path, bone_shape_type="NONE")
    except TypeError:
        bpy.ops.import_scene.gltf(filepath=path)
    for o in [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.vertex_groups and o.name.lower().startswith("icosphere")]:
        bpy.data.objects.remove(o, do_unlink=True)


def open_glb(path):
    """Start from an empty factory scene and import `path` into it."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import_glb(path)


def after_double_dash():
    """The script's own arguments: everything after `--` on the Blender command line (ValueError when absent)."""
    return sys.argv[sys.argv.index("--") + 1:]


def opt(flag, default):
    """Value following `flag` in the script arguments, else `default`."""
    argv = after_double_dash()
    return argv[argv.index(flag) + 1] if flag in argv else default


def flag(name):
    """True when the bare switch `name` (for example --symmetric) is in the script arguments."""
    return name in after_double_dash()

