import cv2
import numpy as np
import random
import math


def _generate_mask(height, width):
    """
    Generates a composite mask.
    - Lines: Black scratches on white (unchanged logic).
    - Holes (Micro-dust): Inverted logic. Background is black, holes reveal image (white).
      Result: Image is visible ONLY at hole locations, and scratches occlude everything.
    """
    # 1. Mask for Lines (White background, Black scratches)
    mask_lines = np.ones((height, width), dtype=np.uint8) * 255
    
    # === A. Scratchy lines (horizontal & vertical) ===
    num_lines = 50
    for i in range(num_lines):
        orientation = random.choice(['horizontal', 'vertical'])
        line_length = random.randint(300, 400)
        step_size = 6
        num_ellipses = int(line_length / step_size)

        if orientation == 'horizontal':
            start_x = random.randint(0, max(0, width - line_length))
            start_y = random.randint(0, height - 1)
            for j in range(num_ellipses):
                center_x = start_x + j * step_size
                if center_x >= width:
                    break
                jitter_y = random.randint(-2, 2)
                center_y = min(max(start_y + jitter_y, 0), height - 1)
                axis_length = random.randint(5, 15)
                axis_thickness = random.randint(1, 2)
                angle = random.randint(0, 180)
                cv2.ellipse(mask_lines, (center_x, center_y), (axis_length, axis_thickness), angle, 0, 360, 0, -1)
        else:  # vertical
            start_x = random.randint(0, width - 1)
            start_y = random.randint(0, max(0, height - line_length))
            for j in range(num_ellipses):
                center_y = start_y + j * step_size
                if center_y >= height:
                    break
                jitter_x = random.randint(-2, 2)
                center_x = min(max(start_x + jitter_x, 0), width - 1)
                axis_length = random.randint(5, 15)
                axis_thickness = random.randint(1, 2)
                angle = random.randint(0, 180)
                cv2.ellipse(mask_lines, (center_x, center_y), (axis_length, axis_thickness), angle, 0, 360, 0, -1)

    # 2. Mask for Holes (Black background, White holes)
    mask_holes = np.zeros((height, width), dtype=np.uint8)
    
    # === B. Dense micro-dust (Inverted: Holes reveal image) ===
    grid_size = 12
    density_prob = 0.6 # High density to reveal enough image

    for y in range(0, height, grid_size):
        for x in range(0, width, grid_size):
            if random.random() < density_prob:
                offset_x = random.randint(1, grid_size - 1)
                offset_y = random.randint(1, grid_size - 1)
                center_x = min(x + offset_x, width - 1)
                center_y = min(y + offset_y, height - 1)

                axis_length = random.randint(8, 16)
                axis_thickness = random.randint(3, 6)
                angle = random.randint(0, 180)
                # Draw white to reveal image
                # color: 255 (White)
                cv2.ellipse(mask_holes, (center_x, center_y), (axis_length, axis_thickness), angle, 0, 360, 255, -1)

    # Combine: Holes reveal image, Lines scratch it out.
    # Result = mask_holes (0 or 255) * mask_lines (0 or 255) / 255
    # If mask_holes is 0 (background) -> 0 (Black)
    # If mask_holes is 255 (hole) AND mask_lines is 255 (no line) -> 255 (Show Image)
    # If mask_holes is 255 (hole) AND mask_lines is 0 (line) -> 0 (Black Line)
    
    combined_mask = cv2.bitwise_and(mask_holes, mask_lines)

    # Gaussian blur to soften edges
    blurred_mask = cv2.GaussianBlur(combined_mask, (5, 5), 0)

    # Convert to 3-channel normalized float
    mask_3c = cv2.cvtColor(blurred_mask, cv2.COLOR_GRAY2BGR)
    mask_normalized = mask_3c / 255.0

    return mask_normalized


def apply_distortion(frames):
    """
    Applies distortion to a sequence of frames using the v2 method:
    composite mask (scratchy lines + micro-dust) and static sine-wave warp.
    Chromatic aberration removed.

    Args:
        frames (np.ndarray): Input frames of shape (T, H, W, C) or (T, C, H, W).
                             Assumed to be in range [0, 255] if uint8, or [0, 1] if float.

    Returns:
        np.ndarray: Distorted frames with the same shape and dtype as input.
    """

    # Ensure working with (T, H, W, C) for cv2 processing
    is_channel_first = False
    if frames.ndim == 4 and frames.shape[1] in [1, 3]:
        is_channel_first = True
        frames = frames.transpose(0, 2, 3, 1)  # (T, C, H, W) -> (T, H, W, C)

    if not isinstance(frames, np.ndarray):
        try:
            frames = frames.numpy()
        except:
            pass

    num_frames, height, width, channels = frames.shape
    distorted_frames = np.zeros_like(frames)

    # --- Pre-compute static mask (same for all frames in this video) ---
    mask_normalized = _generate_mask(height, width)

    # --- Pre-compute static distortion map ---
    map_x_base, map_y_base = np.meshgrid(np.arange(width), np.arange(height))
    map_x_base = map_x_base.astype(np.float32)
    map_y_base = map_y_base.astype(np.float32)

    amplitude = 12.0
    frequency = 0.03
    offset_x = amplitude * np.sin(map_y_base * frequency)
    map_x_static = map_x_base + offset_x
    map_y_static = map_y_base

    # --- Distortion Application Loop ---

    for t in range(num_frames):
        frame = frames[t].copy()

        # If input is float [0, 1], convert to uint8 for cv2 operations
        is_float = False
        if frame.dtype == np.float32 or frame.dtype == np.float64:
            is_float = True
            frame = (frame * 255).astype(np.uint8)

        # A. Composite mask (No ghosting)
        frame_masked = (frame * mask_normalized).astype(np.uint8)

        # B. Static sine-wave distortion
        frame_final = cv2.remap(frame_masked, map_x_static, map_y_static,
                                interpolation=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)

        # Convert back to original dtype if needed
        if is_float:
            frame_final = frame_final.astype(np.float32) / 255.0

        distorted_frames[t] = frame_final

    if is_channel_first:
        distorted_frames = distorted_frames.transpose(0, 3, 1, 2)  # (T, H, W, C) -> (T, C, H, W)

    return distorted_frames
