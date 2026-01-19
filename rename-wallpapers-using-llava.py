#!/usr/bin/env python3
"""
Advanced Wallpaper Renamer - Using LLaVA (Much Better AI)
Generates highly descriptive 2-3 word names that capture the essence
Format: sunset-mountain-peak.png, neon-city-rain.jpg, etc.
"""

import os
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration
import re

def setup_model():
    """Load LLaVA 1.5 - Much more powerful vision model"""
    print("🔄 Loading LLaVA 1.5 model...")
    print("   (More powerful AI, ~13GB download first time)")
    print("   (With your RTX 4060, this will be fast!)\n")
    
    model_id = "llava-hf/llava-1.5-7b-hf"
    
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,  # Use FP16 for speed on GPU
        device_map="auto"  # Automatically use GPU
    )
    
    print(f"✓ LLaVA loaded on GPU with FP16\n")
    return processor, model

def generate_descriptive_name(image_path, processor, model):
    """
    Use LLaVA to generate highly descriptive, evocative filename
    Asks AI to be specific about mood, style, and key elements
    """
    try:
        image = Image.open(image_path).convert('RGB')
        
        # Craft a specific prompt for wallpaper naming
        prompt = """USER: <image>
You are analyzing a wallpaper image. Describe the MOST distinctive and evocative elements in exactly 2-3 words separated by spaces. Focus on:
- The main subject or scene
- The mood/atmosphere (e.g., "neon", "misty", "golden", "stormy")
- Specific visual elements that make it unique

Be highly specific and visual. Examples of good descriptions:
- "neon cyberpunk alley"
- "misty mountain lake"
- "golden desert dunes"
- "stormy ocean waves"
- "cherry blossom path"

Give ONLY the 2-3 word description, nothing else.
ASSISTANT:"""

        inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)
        
        # Generate with better parameters for concise output
        output = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
        
        # Decode and clean
        description = processor.decode(output[0], skip_special_tokens=True)
        
        # Extract just the assistant's response
        if "ASSISTANT:" in description:
            description = description.split("ASSISTANT:")[-1].strip()
        
        return description
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return None

def clean_to_filename(description):
    """
    Convert description to clean hyphenated filename
    Takes the AI's 2-3 words and makes them filename-safe
    """
    # Remove quotes, punctuation
    description = description.strip('"\'.,!?')
    
    # Convert to lowercase
    words = description.lower().split()
    
    # Take first 2-4 words (in case AI gave a bit more)
    words = words[:4]
    
    # Clean each word
    words = [re.sub(r'[^a-z0-9]', '', w) for w in words]
    
    # Remove empty and very short words
    words = [w for w in words if len(w) > 1]
    
    # Limit to 3 words max for clean names
    words = words[:3]
    
    return '-'.join(words) if words else "wallpaper"

def rename_wallpapers(folder_path, dry_run=True):
    """
    Rename wallpapers with highly descriptive names
    """
    folder = Path(folder_path).expanduser()
    
    # Find all images
    image_exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
    images = sorted([f for f in folder.iterdir() 
                    if f.is_file() and f.suffix.lower() in image_exts])
    
    if not images:
        print("❌ No images found!")
        return
    
    print(f"📁 Found {len(images)} wallpapers\n")
    print("─" * 70)
    
    # Load the powerful model
    processor, model = setup_model()
    
    used_names = {}
    renamed = 0
    
    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name}")
        
        # Get AI description
        description = generate_descriptive_name(img_path, processor, model)
        
        if not description:
            print("   ⚠ Skipped\n")
            continue
        
        # Generate filename
        base_name = clean_to_filename(description)
        
        # Handle duplicates
        if base_name in used_names:
            used_names[base_name] += 1
            new_name = f"{base_name}-{used_names[base_name]}{img_path.suffix.lower()}"
        else:
            used_names[base_name] = 1
            new_name = f"{base_name}{img_path.suffix.lower()}"
        
        new_path = folder / new_name
        
        print(f"   AI: \"{description}\"")
        print(f"   →  {new_name}")
        
        if dry_run:
            print(f"   [PREVIEW]")
        else:
            try:
                counter = 2
                while new_path.exists() and new_path != img_path:
                    new_name = f"{base_name}-{counter}{img_path.suffix.lower()}"
                    new_path = folder / new_name
                    counter += 1
                
                img_path.rename(new_path)
                print(f"   ✓ Renamed!")
                renamed += 1
            except Exception as e:
                print(f"   ✗ Failed: {e}")
        
        print()
    
    print("─" * 70)
    if dry_run:
        print("🔍 PREVIEW MODE")
        print("   Uncomment the last 3 lines to actually rename")
    else:
        print(f"✓ Done! Renamed {renamed}/{len(images)} wallpapers")

if __name__ == "__main__":
    WALLPAPER_DIR = "~/Pictures/Wallpapers"
    
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "ADVANCED WALLPAPER RENAMER (LLaVA)" + " " * 18 + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    
    # STEP 1: Preview
    # print("🔍 PREVIEW MODE\n")
    # rename_wallpapers(WALLPAPER_DIR, dry_run=True)
    
    # STEP 2: Uncomment to rename
    print("\n" + "═" * 70)
    print("🚀 ACTUAL RENAMING\n")
    rename_wallpapers(WALLPAPER_DIR, dry_run=False)