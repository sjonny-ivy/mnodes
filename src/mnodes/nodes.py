from inspect import cleandoc
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np
import scipy.ndimage
import random
from nodes import MAX_RESOLUTION

from .utility import tensor2pil, pil2tensor, tensor2np
from comfy_api.latest._ui import ImageSaveHelper, FolderType


class Example:
    """
    A example node

    Class methods
    -------------
    INPUT_TYPES (dict):
        Tell the main program input parameters of nodes.
    IS_CHANGED:
        optional method to control when the node is re executed.

    Attributes
    ----------
    RETURN_TYPES (`tuple`):
        The type of each element in the output tulple.
    RETURN_NAMES (`tuple`):
        Optional: The name of each output in the output tulple.
    FUNCTION (`str`):
        The name of the entry-point method. For example, if `FUNCTION = "execute"` then it will run Example().execute()
    OUTPUT_NODE ([`bool`]):
        If this node is an output node that outputs a result/image from the graph. The SaveImage node is an example.
        The backend iterates on these output nodes and tries to execute all their parents if their parent graph is properly connected.
        Assumed to be False if not present.
    CATEGORY (`str`):
        The category the node should appear in the UI.
    execute(s) -> tuple || None:
        The entry point method. The name of this method must be the same as the value of property `FUNCTION`.
        For example, if `FUNCTION = "execute"` then this method's name must be `execute`, if `FUNCTION = "foo"` then it must be `foo`.
    """
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        """
            Return a dictionary which contains config for all input fields.
            Some types (string): "MODEL", "VAE", "CLIP", "CONDITIONING", "LATENT", "IMAGE", "INT", "STRING", "FLOAT".
            Input types "INT", "STRING" or "FLOAT" are special values for fields on the node.
            The type can be a list for selection.

            Returns: `dict`:
                - Key input_fields_group (`string`): Can be either required, hidden or optional. A node class must have property `required`
                - Value input_fields (`dict`): Contains input fields config:
                    * Key field_name (`string`): Name of a entry-point method's argument
                    * Value field_config (`tuple`):
                        + First value is a string indicate the type of field or a list for selection.
                        + Secound value is a config for type "INT", "STRING" or "FLOAT".
        """
        return {
            "required": {
                "image": ("Image", { "tooltip": "This is an image"}),
                "int_field": ("INT", {
                    "default": 0,
                    "min": 0, #Minimum value
                    "max": 4096, #Maximum value
                    "step": 64, #Slider's step
                    "display": "number" # Cosmetic only: display as "number" or "slider"
                }),
                "float_field": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.01,
                    "round": 0.001, #The value represeting the precision to round to, will be set to the step value by default. Can be set to False to disable rounding.
                    "display": "number"}),
                "print_to_screen": (["enable", "disable"],),
                "string_field": ("STRING", {
                    "multiline": False, #True if you want the field to look like the one on the ClipTextEncode node
                    "default": "Hello World!"
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    #RETURN_NAMES = ("image_output_name",)
    DESCRIPTION = cleandoc(__doc__)
    FUNCTION = "test"

    #OUTPUT_NODE = False
    #OUTPUT_TOOLTIPS = ("",) # Tooltips for the output node

    CATEGORY = "Example"

    def test(self, image, string_field, int_field, float_field, print_to_screen):
        if print_to_screen == "enable":
            print(f"""Your input contains:
                string_field aka input text: {string_field}
                int_field: {int_field}
                float_field: {float_field}
            """)
        #do some processing on the image, in this example I just invert it
        image = 1.0 - image
        return (image,)

    """
        The node will always be re executed if any of the inputs change but
        this method can be used to force the node to execute again even when the inputs don't change.
        You can make this node return a number or a string. This value will be compared to the one returned the last time the node was
        executed, if it is different the node will be executed again.
        This method is used in the core repo for the LoadImage node where they return the image hash as a string, if the image hash
        changes between executions the LoadImage node is executed again.
    """
    #@classmethod
    #def IS_CHANGED(s, image, string_field, int_field, float_field, print_to_screen):
    #    return ""

class MaskEdgeDetection:
    CATEGORY = "mnodes/masking"
    DESCRIPTION = "Create a mask around the edges of a sharp mask"
    @classmethod    
    def INPUT_TYPES(s):
        return { "required":  { 
            "mask": ("MASK",), 
            "thickness": ("INT", {"default": 1, "min": 0, "max": MAX_RESOLUTION, "step": 1}),
            "blur": ("INT", {"default": 0, "min": 0, "max": MAX_RESOLUTION, "step": 1}),
        }}
    RETURN_TYPES = ("MASK",)
    FUNCTION = "create_mask_edge"
    
    def create_mask_edge(self, mask, thickness, blur):
        out = []

        num_mask = mask.numpy().astype(np.float32)

        ## Normalize the mask; any value above 0 is 1
        binary_mask = num_mask > 0
        output = torch.from_numpy(binary_mask)

        ## Blur the mask; the mask will be between 0 and 1 across the edges          
        pil_image = tensor2pil(output.cpu().detach())[0]
        pil_image = pil_image.filter(ImageFilter.GaussianBlur(thickness / 2))

        ## Clip the mask levels, any value outside of 0 and 1 will be set to 1
        num_blurred = np.array(pil_image).astype(np.float32)
        edge = np.where((num_blurred > 0) & (num_blurred < 254), 255, 0)
        edge_tensor = torch.from_numpy(edge)

        if (blur > 0):       
            pil_image = tensor2pil(edge_tensor)[0]
            pil_image = pil_image.filter(ImageFilter.GaussianBlur(blur))
            edge_tensor = pil2tensor(pil_image)

        return (edge_tensor,)

class CombinedMaskPreview:
    CATEGORY = "mnodes/masking"
    DESCRIPTION = "Preview a mask combined with an image"
    OUTPUT_NODE = True
    
    @classmethod
    def INPUT_TYPES(s):
        return { "required":  { 
            "mask": ("MASK",), 
            "image": ("IMAGE",) 
        }}
    RETURN_TYPES = ()
    FUNCTION = "preview_mask"

    def preview_mask(self, mask, image):
        # Convert tensors to PIL images
        mask_pil = tensor2pil(mask)[0]
        image_pil = tensor2pil(image)[0]
        
        # Ensure mask and image have the same dimensions
        if mask_pil.size != image_pil.size:
            mask_pil = mask_pil.resize(image_pil.size, Image.Resampling.LANCZOS)
        
        # Convert mask to grayscale if it's not already
        if mask_pil.mode != 'L':
            mask_pil = mask_pil.convert('L')
        
        # Create a colorized version of the mask (red overlay)
        # Convert mask to numpy array for processing
        mask_array = np.array(mask_pil, dtype=np.float32) / 255.0
        
        # Map mask values to maximum 50% opacity (0.0 to 0.5 range)
        mask_opacity = mask_array * 0.5
        
        # Create a neon pink overlay with RGBA (including alpha channel)
        neon_pink_overlay = np.zeros((*mask_array.shape, 4), dtype=np.float32)
        neon_pink_overlay[:, :, 0] = 1.0          # Red channel (full red)
        neon_pink_overlay[:, :, 1] = 0.2          # Green channel (some green for pink)
        neon_pink_overlay[:, :, 2] = 0.8          # Blue channel (high blue for pink)
        neon_pink_overlay[:, :, 3] = mask_opacity # Alpha channel (0.0 to 0.5)
        
        # Convert back to PIL with RGBA mode
        neon_pink_overlay_pil = Image.fromarray((neon_pink_overlay * 255).astype(np.uint8), 'RGBA')
        
        # Convert original image to RGBA if it isn't already
        if image_pil.mode != 'RGBA':
            image_pil = image_pil.convert('RGBA')
        
        # Composite the neon pink overlay onto the original image
        result_pil = Image.alpha_composite(image_pil, neon_pink_overlay_pil)
        
        # Convert back to tensor for display
        combined = pil2tensor(result_pil)

        # Save in temp folder to display
        display_values = ImageSaveHelper.save_images(
            combined,
            filename_prefix="ComfyUI_temp_" + ''.join(random.choice("abcdefghijklmnopqrstupvxyz") for _ in range(5)),
            folder_type=FolderType.temp,
            cls=None,
            compress_level=1,
        )
        
        # Display the image in the panel (ComfyUI will handle this automatically for OUTPUT_NODE)
        return {"ui": {"images": display_values}}

class IndexGenerator:
    CATEGORY = "mnodes/masking"
    DESCRIPTION = "Generate Florence2 indices"
    @classmethod
    def INPUT_TYPES(s):
        return { "required":  { 
            "select_all": ("BOOLEAN", {"default": True}),
            "m0": ("BOOLEAN", {"default": False}),
            "m1": ("BOOLEAN", {"default": False}),
            "m2": ("BOOLEAN", {"default": False}),
            "m3": ("BOOLEAN", {"default": False}),
            "m4": ("BOOLEAN", {"default": False}),
            "m5": ("BOOLEAN", {"default": False}),
            "m6": ("BOOLEAN", {"default": False}),
            "m7": ("BOOLEAN", {"default": False}),
        }}
    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate_indices"

    def generate_indices(self, select_all, m0, m1, m2, m3, m4, m5, m6, m7):
        if select_all:
            return ("",)
        else:
            indices = []

            if m0:
                indices.append(0)
            if m1:
                indices.append(1)
            if m2:
                indices.append(2)
            if m3:
                indices.append(3)
            if m4:
                indices.append(4)  
            if m5:
                indices.append(5)
            if m6:
                indices.append(6)
            if m7:
                indices.append(7)

            # Combine list into one string of indices
            output = ",".join(map(str, indices))
            print(output)
            return (output,)
        
class SelectMask:
    CATEGORY = "mnodes/selection"
    @classmethod
    def INPUT_TYPES(s):
        return { "required":  { "true_mask": ("MASK",), "false_mask": ("MASK",), "value": ("BOOLEAN", {"default": True}) }}
    RETURN_TYPES = ("MASK",)
    FUNCTION = "select_mask"

    def select_mask(self, true_mask, false_mask, value):
        if value:
            return (true_mask,)
        else:
            return (false_mask,)

class SelectImage:
    CATEGORY = "mnodes/selection"
    @classmethod
    def INPUT_TYPES(s):
        return { "required":  { "true_image": ("IMAGE",), "false_image": ("IMAGE",), "value": ("BOOLEAN", {"default": True}) }}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "select_image"

    def select_image(self, true_image, false_image, value):
        if value:
            return (true_image,)
        else:
            return (false_image,)

# A dictionary that contains all nodes you want to export with their names
# NOTE: names should be globally unique
NODE_CLASS_MAPPINGS = {
    "Example": Example,
    "Mask Edge Detection": MaskEdgeDetection,
    "Combined Mask Preview": CombinedMaskPreview,
    "Index Generator": IndexGenerator,
    # Selectors
    "Select Mask": SelectMask,
    "Select Image": SelectImage,
}

# A dictionary that contains the friendly/humanly readable titles for the nodes
NODE_DISPLAY_NAME_MAPPINGS = {
    "Example": "Example Node",
    "MaskEdgeDetection": "Mask Edge Detection",
    "Combined Mask Preview": "Combined Mask Preview",
    "Index Generator": "Generate Florence2 indices",
    "Select Mask": "Select Mask",
    "Select Image": "Select Image",
}
