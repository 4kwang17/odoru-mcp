"""Runs INSIDE Blender (blender --background --python job.py -- config.json).

Standalone on purpose (Blender's bundled Python has no odoru install). Steps:
import PMX (+ stage) with MMD Tools, physics fix-ups, import the VMDs, build
the look (toon shading, outlines, dusk stage, bloom, ray-traced reflections),
bake rigid bodies, render PNG frames with progress lines on stdout.
"""

import json
import math
import os
import sys
import time

import bpy

PROGRESS = "ODORU_PROGRESS"
CYCLES = False  # set in main(): some look nodes need Cycles-specific variants


def log(msg):
    print(f"ODORU_LOG {msg}", flush=True)


def load_config():
    argv = sys.argv
    cfg_path = argv[argv.index("--") + 1]
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)


def enable_mmd_tools():
    import addon_utils

    for mod in ("bl_ext.user_default.mmd_tools", "mmd_tools"):
        try:
            addon_utils.enable(mod, default_set=True, persistent=False)
            if hasattr(bpy.ops, "mmd_tools") and hasattr(bpy.ops.mmd_tools, "import_model"):
                return mod
        except Exception as e:  # noqa: BLE001
            log(f"enable {mod} failed: {e}")
    raise RuntimeError("MMD Tools add-on could not be enabled")


def pick_engine(want):
    items = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if want == "eevee":
        for e in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            if e in items:
                return e
    if want == "cycles":
        return "CYCLES"
    return "BLENDER_WORKBENCH"


def select_only(objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def find_root(before):
    new = [o for o in bpy.data.objects if o.name not in before]
    roots = [o for o in new if getattr(o, "mmd_type", "") == "ROOT"]
    return (roots[0] if roots else None), new


def import_pmx(path, scale, types=None):
    before = {o.name for o in bpy.data.objects}
    kw = {"filepath": path, "scale": scale}
    if types:
        kw["types"] = set(types)
    bpy.ops.mmd_tools.import_model(**kw)
    return find_root(before)


def model_meshes(root, new_objs):
    return [o for o in new_objs if o.type == "MESH" and getattr(o, "mmd_type", "") == "NONE"
            and not o.name.startswith(("rigidbodies", "joints"))
            and getattr(getattr(o, "rigid_body", None), "type", None) is None]


def physics_fixups(root, new_objs, fx, scene):
    rigids = [o for o in new_objs if getattr(o, "mmd_type", "") == "RIGID_BODY"]
    report = {"rigid_bodies": len(rigids)}
    if not rigids:
        return report
    if fx.get("inflate_colliders", True):
        k = float(fx.get("collider_scale", 1.12))
        n = 0
        for o in rigids:
            if o.mmd_rigid.type == "0":  # bone-following = body collider
                o.mmd_rigid.size = tuple(s * k for s in o.mmd_rigid.size)
                n += 1
        report["colliders_inflated"] = n
    select_only([root], root)
    bpy.ops.mmd_tools.build_rig()
    rbw = scene.rigidbody_world
    if rbw is not None:
        if fx.get("physics_substeps", True):
            # scale with model complexity so heavy rigs (100+ bodies) still bake in reasonable time
            dyn = sum(1 for o in rigids if o.mmd_rigid.type != "0")
            sub, it = (20, 40) if dyn <= 60 else ((14, 30) if dyn <= 150 else (10, 20))
            rbw.substeps_per_frame = max(rbw.substeps_per_frame, int(fx.get("substeps", sub)))
            rbw.solver_iterations = max(rbw.solver_iterations, int(fx.get("solver_iterations", it)))
        report["substeps"] = rbw.substeps_per_frame
        report["solver_iterations"] = rbw.solver_iterations
    return report


def import_vmd(path, targets, scale):
    if not path:
        return
    select_only(targets, targets[0])
    bpy.ops.mmd_tools.import_vmd(filepath=path, scale=scale, margin=0, update_scene_settings=False,
                                 use_pose_mode=False, bone_mapper="PMX")


# ----------------------------------------------------------------------------- look
def toon_material(mat, shadow=(0.74, 0.68, 0.84), rim=0.35, alpha_from_mmd=True):
    """Replace a material with a cel shader: 2-band ramp x base colour/texture + rim + alpha."""
    nt = mat.node_tree
    if nt is None:
        mat.use_nodes = True
        nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    tex = nodes.get("mmd_base_tex")
    img = tex.image if tex is not None and getattr(tex, "image", None) is not None else None
    mmd = getattr(mat, "mmd_material", None)
    col = tuple(mmd.diffuse_color) if mmd is not None else (0.8, 0.8, 0.8)
    alpha = float(mmd.alpha) if (mmd is not None and alpha_from_mmd) else 1.0
    # keep MMD Tools' texture node (its UV routing handles models with extra UV layers); drop the rest
    keep = set()
    if img is not None:
        stack = [tex]
        while stack:
            nd = stack.pop()
            if nd.name in keep:
                continue
            keep.add(nd.name)
            stack += [lk.from_node for sock in nd.inputs for lk in sock.links]
    for nd in list(nodes):
        if nd.name not in keep:
            nodes.remove(nd)
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    diff = nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = nodes.new("ShaderNodeShaderToRGB")
    links.new(diff.outputs[0], s2r.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].color = (*shadow, 1)
    ramp.color_ramp.elements[1].position = 0.36
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    links.new(s2r.outputs["Color"], ramp.inputs["Fac"])
    base = nodes.new("ShaderNodeRGB")
    base.outputs[0].default_value = (*col, 1)
    mul = nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    links.new(ramp.outputs["Color"], mul.inputs[6])
    alpha_socket = None
    if img is not None:
        t = tex
        tint = nodes.new("ShaderNodeMix")
        tint.data_type = "RGBA"
        tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 1.0
        links.new(t.outputs["Color"], tint.inputs[6])
        links.new(base.outputs[0], tint.inputs[7])
        links.new(tint.outputs[2], mul.inputs[7])
        alpha_socket = t.outputs["Alpha"]
    else:
        links.new(base.outputs[0], mul.inputs[7])
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    rr = nodes.new("ShaderNodeValToRGB")
    rr.color_ramp.interpolation = "CONSTANT"
    rr.color_ramp.elements[1].position = 0.72
    rr.color_ramp.elements[1].color = (rim, rim * 0.92, rim * 0.85, 1)
    rr.color_ramp.elements[0].color = (0, 0, 0, 1)
    links.new(lw.outputs["Facing"], rr.inputs["Fac"])
    add = nodes.new("ShaderNodeMix")
    add.data_type = "RGBA"
    add.blend_type = "ADD"
    add.inputs[0].default_value = 1.0
    links.new(mul.outputs[2], add.inputs[6])
    links.new(rr.outputs["Color"], add.inputs[7])
    emit = nodes.new("ShaderNodeEmission")
    links.new(add.outputs[2], emit.inputs["Color"])
    mix = nodes.new("ShaderNodeMixShader")
    transp = nodes.new("ShaderNodeBsdfTransparent")
    if alpha_socket is not None:
        if alpha < 0.999:
            am = nodes.new("ShaderNodeMath")
            am.operation = "MULTIPLY"
            am.inputs[1].default_value = alpha
            links.new(alpha_socket, am.inputs[0])
            links.new(am.outputs[0], mix.inputs[0])
        else:
            links.new(alpha_socket, mix.inputs[0])
    else:
        mix.inputs[0].default_value = alpha
    links.new(transp.outputs[0], mix.inputs[1])
    if CYCLES:  # Shader-to-RGB is EEVEE-only (black in Cycles): flat shadow-tone emission + a soft diffuse lift
        src = mul.inputs[7].links[0].from_socket
        amb = nodes.new("ShaderNodeMix")
        amb.data_type = "RGBA"
        amb.blend_type = "MULTIPLY"
        amb.inputs[0].default_value = 1.0
        amb.inputs[7].default_value = (*shadow, 1)
        links.new(src, amb.inputs[6])
        add2 = nodes.new("ShaderNodeMix")
        add2.data_type = "RGBA"
        add2.blend_type = "ADD"
        add2.inputs[0].default_value = 1.0
        links.new(amb.outputs[2], add2.inputs[6])
        links.new(rr.outputs["Color"], add2.inputs[7])
        flat = nodes.new("ShaderNodeEmission")
        links.new(add2.outputs[2], flat.inputs["Color"])
        dim = nodes.new("ShaderNodeMix")
        dim.data_type = "RGBA"
        dim.blend_type = "MULTIPLY"
        dim.inputs[0].default_value = 1.0
        dim.inputs[7].default_value = (0.25, 0.25, 0.25, 1)
        links.new(src, dim.inputs[6])
        lit = nodes.new("ShaderNodeBsdfDiffuse")
        links.new(dim.outputs[2], lit.inputs["Color"])
        both = nodes.new("ShaderNodeAddShader")
        links.new(flat.outputs[0], both.inputs[0])
        links.new(lit.outputs[0], both.inputs[1])
        links.new(both.outputs[0], mix.inputs[2])
    else:
        links.new(emit.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    mat.use_backface_culling = False
    mat.diffuse_color = (*col, alpha)  # viewport colour: what the Workbench engine shows


def outline_material(color=(0.06, 0.04, 0.08), name="odoru_outline", cull=True):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1)
    if cull and CYCLES:  # Cycles ignores backface culling: hide the inverted hull's back faces in the shader
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geo.outputs["Backfacing"], mx.inputs[0])
        nt.links.new(e.outputs[0], mx.inputs[1])
        nt.links.new(tr.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], o.inputs["Surface"])
    else:
        nt.links.new(e.outputs[0], o.inputs["Surface"])
    m.use_backface_culling = cull
    m.diffuse_color = (*color, 1)
    return m


def add_outline(obj, thickness):
    if obj.type != "MESH" or len(obj.data.polygons) == 0:
        return
    mat = outline_material()
    obj.data.materials.append(mat)
    mod = obj.modifiers.new("odoru_outline", "SOLIDIFY")
    mod.thickness = thickness
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.use_rim = False
    mod.material_offset = len(obj.data.materials) - 1


def gradient_world(top, bottom, strength=1.0):
    w = bpy.data.worlds.new("odoru_world")
    bpy.context.scene.world = w
    w.use_nodes = True
    w.color = tuple((a + b) / 2 for a, b in zip(top, bottom))  # flat background the Workbench engine uses
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Window"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*bottom, 1)
    ramp.color_ramp.elements[1].color = (*top, 1)
    ramp.color_ramp.elements[0].position = 0.25
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.inputs["Color1"].default_value = (0.26, 0.24, 0.3, 1)  # ambient light seen by surfaces
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Color2"])
    nt.links.new(mix.outputs[0], bg.inputs["Color"])
    nt.links.new(bg.outputs[0], out.inputs["Surface"])


def dusk_stage(model_h, beat_frames, palette):
    """Round dance floor with concentric rings that pulse on the beat + a ring of lanterns."""
    r = model_h * 2.4
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=r, fill_type="TRIFAN", location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "odoru_floor"
    m = bpy.data.materials.new("odoru_floor")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*palette["floor"], 1)
    bsdf.inputs["Roughness"].default_value = 0.18
    tc = nt.nodes.new("ShaderNodeTexCoord")
    length = nt.nodes.new("ShaderNodeVectorMath")
    length.operation = "LENGTH"
    nt.links.new(tc.outputs["Object"], length.inputs[0])
    scale = nt.nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = 6.0 / r
    nt.links.new(length.outputs["Value"], scale.inputs[0])
    fr = nt.nodes.new("ShaderNodeMath")
    fr.operation = "FRACT"
    nt.links.new(scale.outputs[0], fr.inputs[0])
    ring = nt.nodes.new("ShaderNodeMath")
    ring.operation = "GREATER_THAN"
    ring.inputs[1].default_value = 0.93
    nt.links.new(fr.outputs[0], ring.inputs[0])
    edge = nt.nodes.new("ShaderNodeMath")
    edge.operation = "LESS_THAN"
    edge.inputs[1].default_value = 5.9
    nt.links.new(scale.outputs[0], edge.inputs[0])
    both = nt.nodes.new("ShaderNodeMath")
    both.operation = "MULTIPLY"
    nt.links.new(ring.outputs[0], both.inputs[0])
    nt.links.new(edge.outputs[0], both.inputs[1])
    pulse = nt.nodes.new("ShaderNodeValue")
    pulse.name = "odoru_pulse"
    pulse.outputs[0].default_value = 1.0
    strength = nt.nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY"
    nt.links.new(both.outputs[0], strength.inputs[0])
    nt.links.new(pulse.outputs[0], strength.inputs[1])
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = (*palette["ring"], 1)
    nt.links.new(strength.outputs[0], emis.inputs["Strength"])
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(bsdf.outputs[0], add.inputs[0])
    nt.links.new(emis.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Surface"])
    floor.data.materials.append(m)
    # beat pulse keys on the ring emission
    if beat_frames:
        fc_owner = pulse.outputs[0]
        for f in beat_frames:
            fc_owner.default_value = 5.0
            fc_owner.keyframe_insert("default_value", frame=f)
            fc_owner.default_value = 0.9
            fc_owner.keyframe_insert("default_value", frame=f + 6)
    # lanterns
    lm = bpy.data.materials.new("odoru_lantern")
    lm.use_nodes = True
    ln = lm.node_tree
    ln.nodes.clear()
    lo = ln.nodes.new("ShaderNodeOutputMaterial")
    le = ln.nodes.new("ShaderNodeEmission")
    le.inputs["Color"].default_value = (*palette["lantern"], 1)
    le.inputs["Strength"].default_value = 6.0
    ln.links.new(le.outputs[0], lo.inputs["Surface"])
    for i in range(12):  # far ring, well behind any camera position
        a = 2 * math.pi * (i + 0.5) / 12
        x, y = (r * 2.6) * math.cos(a), (r * 2.6) * math.sin(a)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=model_h * 0.11,
                                             location=(x, y, model_h * 1.25))
        lan = bpy.context.active_object
        lan.scale = (1.0, 1.0, 1.35)
        lan.data.materials.append(lm)
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=model_h * 0.012, depth=model_h * 1.15,
                                            location=(x, y, model_h * 0.575))
        post = bpy.context.active_object
        post.data.materials.append(outline_material(palette["post"], name="odoru_post", cull=False))
    return floor


PALETTES = {
    "dusk": {"top": (0.10, 0.11, 0.30), "bottom": (0.95, 0.47, 0.28), "floor": (0.08, 0.05, 0.07),
             "ring": (1.0, 0.55, 0.25), "lantern": (1.0, 0.62, 0.3), "post": (0.05, 0.04, 0.05),
             "sun": (1.0, 0.88, 0.78), "rim": (0.55, 0.65, 1.0)},
    "night": {"top": (0.02, 0.02, 0.06), "bottom": (0.10, 0.08, 0.22), "floor": (0.03, 0.03, 0.05),
              "ring": (0.4, 0.75, 1.0), "lantern": (1.0, 0.45, 0.6), "post": (0.05, 0.05, 0.06),
              "sun": (0.85, 0.85, 1.0), "rim": (1.0, 0.5, 0.8)},
}


def compositor_bloom(scene, strength=0.6):
    try:
        if hasattr(scene, "compositing_node_group"):  # Blender 5.x
            ng = bpy.data.node_groups.new("odoru_comp", "CompositorNodeTree")
            gi = ng.nodes.new("NodeGroupInput")
            go = ng.nodes.new("NodeGroupOutput")
            ng.interface.new_socket("Image", in_out="INPUT", socket_type="NodeSocketColor")
            ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            glare = ng.nodes.new("CompositorNodeGlare")
            _setup_glare(glare, strength)
            ng.links.new(gi.outputs[0], glare.inputs[0])
            ng.links.new(glare.outputs[0], go.inputs[0])
            scene.compositing_node_group = ng
        else:  # Blender 4.x
            scene.use_nodes = True
            nt = scene.node_tree
            rl = nt.nodes.get("Render Layers") or nt.nodes.new("CompositorNodeRLayers")
            comp = nt.nodes.get("Composite") or nt.nodes.new("CompositorNodeComposite")
            glare = nt.nodes.new("CompositorNodeGlare")
            _setup_glare(glare, strength)
            nt.links.new(rl.outputs["Image"], glare.inputs[0])
            nt.links.new(glare.outputs[0], comp.inputs[0])
        return True
    except Exception as e:  # noqa: BLE001
        log(f"bloom unavailable: {e}")
        return False


def _setup_glare(glare, strength):
    if "Type" in glare.inputs:  # Blender 5.x: menu socket
        try:
            glare.inputs["Type"].default_value = "Bloom"
        except Exception:  # noqa: BLE001
            glare.inputs["Type"].default_value = "Fog Glow"
    elif hasattr(glare, "glare_type"):
        try:
            glare.glare_type = "BLOOM"
        except Exception:  # noqa: BLE001
            glare.glare_type = "FOG_GLOW"
    for name, val in (("Threshold", 0.85), ("Strength", strength), ("Size", 0.6)):
        if name in glare.inputs:
            try:
                glare.inputs[name].default_value = val
            except Exception:  # noqa: BLE001
                pass
    for attr, val in (("threshold", 0.85), ("mix", -1.0 + strength), ("size", 7), ("quality", "MEDIUM")):
        if hasattr(glare, attr):
            try:
                setattr(glare, attr, val)
            except Exception:  # noqa: BLE001
                pass


def static_camera(model_h, aspect):
    cam_data = bpy.data.cameras.new("odoru_cam")
    cam = bpy.data.objects.new("odoru_cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(30)
    dist = (model_h * 1.2) / (2 * math.tan(math.radians(15))) * (1.0 if aspect >= 1 else 1.25)
    cam.location = (0, -dist, model_h * 0.55)
    cam.rotation_euler = (math.radians(90), 0, 0)
    return cam


def main():
    t0 = time.time()
    cfg = load_config()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mod = enable_mmd_tools()
    log(f"mmd_tools: {mod}")
    scene = bpy.context.scene
    scale = float(cfg.get("scale", 0.08))
    fx = cfg.get("fixups", {})
    report = {"mmd_tools_module": mod}

    root, new_objs = import_pmx(cfg["model"], scale)
    if root is None:
        raise RuntimeError("model import failed")
    meshes = model_meshes(root, new_objs)
    arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
    from mathutils import Vector

    zs = [(o.matrix_world @ Vector(c)).z for o in meshes for c in o.bound_box]
    model_h = max(zs) - min(0.0, min(zs)) if zs else 1.6
    report["model_height_m"] = round(model_h, 3)
    log(f"model imported: {len(meshes)} meshes, height {model_h:.2f} m")

    if cfg.get("physics", True):
        report["physics"] = physics_fixups(root, new_objs, fx, scene)
    else:
        report["physics"] = {"disabled": True}

    stage_objs = []
    if cfg.get("stage"):
        sp = cfg["stage"]
        before = {o.name for o in bpy.data.objects}
        ext = os.path.splitext(sp)[1].lower()
        if ext in (".pmx", ".pmd"):
            bpy.ops.mmd_tools.import_model(filepath=sp, scale=scale, types={"MESH"})
        elif ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=sp)
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=sp)
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=sp)
        stage_objs = [o for o in bpy.data.objects if o.name not in before and o.type == "MESH"]
        log(f"stage imported: {len(stage_objs)} meshes")

    scene.frame_current = 0
    if cfg.get("dance_vmd"):
        import_vmd(cfg["dance_vmd"], [root], scale)
    if cfg.get("lipsync_vmd"):
        import_vmd(cfg["lipsync_vmd"], [root], scale)
    aspect = cfg["resolution"][0] / cfg["resolution"][1]
    scene.render.resolution_x, scene.render.resolution_y = cfg["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.fps = int(cfg.get("fps", 30))
    if cfg.get("camera_vmd"):
        cam_data = bpy.data.cameras.new("odoru_cam")
        cam = bpy.data.objects.new("odoru_cam", cam_data)
        scene.collection.objects.link(cam)
        import_vmd(cfg["camera_vmd"], [cam], scale)
        cam_obj = next((o for o in bpy.data.objects if o.type == "CAMERA"), cam)
    else:
        cam_obj = static_camera(model_h, aspect)
    scene.camera = cam_obj
    cam_obj.data.clip_start = 0.05
    cam_obj.data.clip_end = 300

    global CYCLES
    engine = pick_engine(cfg.get("engine", "eevee"))
    CYCLES = engine == "CYCLES"
    look = cfg.get("look", "toon")
    pal = PALETTES.get(cfg.get("palette", "dusk"), PALETTES["dusk"])
    if look in ("toon", "toon_flat"):
        seen = set()
        for o in meshes + stage_objs:
            for slot in o.material_slots:
                if slot.material and slot.material.name not in seen:
                    seen.add(slot.material.name)
                    toon_material(slot.material, rim=0.0 if o in stage_objs else 0.3)
        if cfg.get("outline", True) and engine != "BLENDER_WORKBENCH":  # Workbench: object outline below
            for o in meshes:
                add_outline(o, model_h * float(cfg.get("outline_width", 0.004)))
        gradient_world(pal["top"], pal["bottom"], 1.0)
        if not stage_objs and cfg.get("builtin_stage", True):
            dusk_stage(model_h, cfg.get("beat_frames", []), pal)
        sun = bpy.data.objects.new("odoru_key", bpy.data.lights.new("odoru_key", "SUN"))
        sun.data.energy = 3.6
        sun.data.color = pal["sun"]
        sun.rotation_euler = (math.radians(58), math.radians(-10), math.radians(-24))
        scene.collection.objects.link(sun)
        rim = bpy.data.objects.new("odoru_rim", bpy.data.lights.new("odoru_rim", "SUN"))
        rim.data.energy = 1.6
        rim.data.color = pal["rim"]
        rim.rotation_euler = (math.radians(-60), 0, math.radians(160))
        scene.collection.objects.link(rim)
        if cfg.get("bloom", True):
            report["bloom"] = compositor_bloom(scene, 0.55)
    else:  # plain MMD Tools materials
        gradient_world(pal["top"], pal["bottom"], 1.0)
        sun = bpy.data.objects.new("odoru_key", bpy.data.lights.new("odoru_key", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = (math.radians(50), 0, math.radians(-30))
        scene.collection.objects.link(sun)

    scene.render.engine = engine
    report["engine"] = engine
    if engine.startswith("BLENDER_EEVEE"):
        ee = scene.eevee
        for attr, val in (("taa_render_samples", int(cfg.get("samples", 16))), ("use_raytracing", True),
                          ("use_shadows", True), ("use_gtao", True)):
            if hasattr(ee, attr):
                try:
                    setattr(ee, attr, val)
                except Exception:  # noqa: BLE001
                    pass
    elif engine == "CYCLES":
        scene.cycles.samples = int(cfg.get("samples", 32))
        scene.cycles.device = "GPU" if cfg.get("cycles_gpu", True) else "CPU"
    elif engine == "BLENDER_WORKBENCH":
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_object_outline = True
        scene.display.shading.object_outline_color = (0.06, 0.04, 0.08)
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    frames = cfg.get("frames")
    f_start, f_end = int(cfg["frame_start"]), int(cfg["frame_end"])
    scene.frame_start = 1
    scene.frame_end = f_end
    if scene.rigidbody_world is not None and cfg.get("physics", True):
        pc = scene.rigidbody_world.point_cache
        pc.frame_start = 1
        pc.frame_end = max(frames) if frames else f_end
        tb = time.time()
        with bpy.context.temp_override(scene=scene, point_cache=pc):
            bpy.ops.ptcache.bake(bake=True)
        report["physics_bake_s"] = round(time.time() - tb, 1)
        log(f"physics baked in {time.time() - tb:.1f}s")

    out_dir = cfg["frames_dir"]
    os.makedirs(out_dir, exist_ok=True)
    if cfg.get("save_blend"):
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "scene.blend"))
    todo = frames if frames else list(range(f_start, f_end + 1))
    tr = time.time()
    for i, f in enumerate(todo):
        scene.frame_set(f)
        scene.render.filepath = os.path.join(out_dir, f"{f:06d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"{PROGRESS} {i + 1}/{len(todo)}", flush=True)
    report["render_s"] = round(time.time() - tr, 1)
    report["total_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "blender_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        print("ODORU_FAILED", flush=True)
        sys.exit(1)
