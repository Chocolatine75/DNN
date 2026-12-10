import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
glb, out = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
obj = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
obj.name = "object"

mat = bpy.data.materials.new("vertex_colors")
mat.use_nodes = True
nodes = mat.node_tree.nodes
bsdf = nodes.get("Principled BSDF")
attr = nodes.new("ShaderNodeVertexColor")
attr.layer_name = obj.data.color_attributes[0].name if obj.data.color_attributes else ""
mat.node_tree.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.6
obj.data.materials.clear()
obj.data.materials.append(mat)

bpy.ops.object.light_add(type="SUN", location=(1, -1, 2))
bpy.context.object.data.energy = 3
bpy.ops.object.camera_add(location=(1.2, -1.2, 0.7), rotation=(1.2, 0, 0.785))
bpy.context.scene.camera = bpy.context.object

bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out, "colors:", [a.name for a in obj.data.color_attributes], "verts:", len(obj.data.vertices))
