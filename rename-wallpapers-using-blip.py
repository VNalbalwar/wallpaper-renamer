#!/usr/bin/env python3
"""
Wallpaper Renamer for Arch Linux + Hyprland
Renames wallpapers in ~/Pictures/Wallpapers based on content
Format: 2-3 words separated by hyphens (e.g., night-city.png)
"""

import os
from pathlib import Path
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
import re

def setup_model():
    """Load BLIP model"""
    print("🔄 Loading AI model...")
    print("   (First run downloads ~1GB, takes 2-3 minutes)\n")
    
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", use_fast=True)
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    print(f"✓ Model loaded on {device.upper()}\n")
    return processor, model, device

def generate_description(image_path, processor, model, device):
    """Get AI description of image"""
    try:
        image = Image.open(image_path).convert('RGB')
        inputs = processor(image, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_length=30)
        description = processor.decode(out[0], skip_special_tokens=True)
        return description
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return None

def clean_to_filename(description):
    """
    Convert AI description to clean 2-3 word hyphenated filename
    Example: "a beautiful mountain sunset" -> "mountain-sunset"
    """
    # Words to remove (articles, common words)
    stop_words = {
        'a', 'an', 'the', 'of', 'in', 'on', 'at', 'to', 'for', 
        'with', 'is', 'are', 'and', 'or', 'but', 'by', 'from',
        'this', 'that', 'these', 'those', 'it', 'its'
    }
    
    # Clean and split
    words = description.lower().split()
    
    # Remove stop words and keep only meaningful ones
    words = [w for w in words if w not in stop_words]
    
    # Clean each word (only alphanumeric)
    words = [re.sub(r'[^a-z0-9]', '', w) for w in words]
    
    # Remove empty strings
    words = [w for w in words if w and len(w) > 1]
    
    # Take only 2-3 words
    words = words[:3]
    
    # Join with hyphens
    return '-'.join(words) if words else "wallpaper"

def rename_wallpapers(folder_path, dry_run=True):
    """
    Rename all wallpapers in the folder
    
    Args:
        folder_path: Path to wallpapers folder
        dry_run: If True, only preview changes
    """
    folder = Path(folder_path).expanduser()
    
    # Find all image files
    image_exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
    images = sorted([f for f in folder.iterdir() 
                    if f.is_file() and f.suffix.lower() in image_exts])
    
    if not images:
        print("❌ No images found in folder!")
        return
    
    print(f"📁 Found {len(images)} wallpapers\n")
    print("─" * 60)
    
    # Load AI model
    processor, model, device = setup_model()
    
    # Track names to avoid duplicates
    used_names = {}
    renamed = 0
    
    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name}")
        
        # Get AI description
        description = generate_description(img_path, processor, model, device)
        
        if not description:
            print("   ⚠ Skipped\n")
            continue
        
        # Generate new name
        base_name = clean_to_filename(description)
        
        # Handle duplicates
        if base_name in used_names:
            used_names[base_name] += 1
            new_name = f"{base_name}-{used_names[base_name]}{img_path.suffix.lower()}"
        else:
            used_names[base_name] = 1
            new_name = f"{base_name}{img_path.suffix.lower()}"
        
        new_path = folder / new_name
        
        print(f"   AI: {description}")
        print(f"   →  {new_name}")
        
        if dry_run:
            print(f"   [PREVIEW - not renamed yet]")
        else:
            # Actually rename
            try:
                # Extra safety check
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
    
    print("─" * 60)
    if dry_run:
        print("🔍 PREVIEW MODE - No files were changed")
        print("   Run with dry_run=False to actually rename")
    else:
        print(f"✓ Done! Renamed {renamed}/{len(images)} wallpapers")

if __name__ == "__main__":
    WALLPAPER_DIR = "~/Pictures/Wallpapers"
    
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 15 + "WALLPAPER RENAMER" + " " * 26 + "║")
    print("╚" + "═" * 58 + "╝")
    print()
    
    # STEP 1: Preview mode (safe)
    # print("🔍 PREVIEW MODE - Shows what will happen\n")
    # rename_wallpapers(WALLPAPER_DIR, dry_run=True)
    
    # STEP 2: Uncomment below to actually rename
    print("\n" + "═" * 60)
    print("🚀 ACTUAL RENAMING\n")
    rename_wallpapers(WALLPAPER_DIR, dry_run=False)