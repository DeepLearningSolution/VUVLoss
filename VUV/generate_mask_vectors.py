#!/usr/bin/env python3
"""
Generate mask vectors from voiced/unvoiced audio pairs
Creates 4 types of mask vectors:
1. time_mask: Time-domain mask
2. freq512_mask: Frequency-domain mask with 512 FFT size
3. freq1024_mask: Frequency-domain mask with 1024 FFT size
4. freq2048_mask: Frequency-domain mask with 2048 FFT size

Output format: int8 (char) with values in range [-128, 127]
Storage format: Raw binary data (.bin files, no header) to minimize file size
This reduces file size by 75% compared to float32 (4 bytes -> 1 byte)
and eliminates header overhead completely
"""

import os
import sys
import numpy as np
import librosa
import argparse
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn.functional as F


def stft_magnitude(x, fft_size, hop_size, win_length, window='hann'):
    """
    Compute STFT magnitude spectrogram
    
    Args:
        x: Input audio signal (numpy array)
        fft_size: FFT size
        hop_size: Hop size
        win_length: Window length
        window: Window type ('hann', 'hamming', etc.)
    
    Returns:
        Magnitude spectrogram (n_frames, n_freq_bins)
    """
    # Convert to torch tensor
    x_torch = torch.from_numpy(x).float().unsqueeze(0)  # (1, T)
    
    # Get window function
    if window == 'hann':
        window_func = torch.hann_window(win_length)
    elif window == 'hamming':
        window_func = torch.hamming_window(win_length)
    else:
        window_func = torch.ones(win_length)
    
    # Compute STFT
    x_stft = torch.stft(
        x_torch,
        n_fft=fft_size,
        hop_length=hop_size,
        win_length=win_length,
        window=window_func,
        return_complex=True,
        center=True,
        pad_mode='reflect',
        normalized=False
    )
    
    # Compute magnitude
    # torch.stft returns (B, freq_bins, frames), so we need to transpose
    # to get (B, frames, freq_bins) to match CleanUNet's stft_loss.py
    magnitude = torch.abs(x_stft).squeeze(0).T  # (n_frames, n_freq_bins)
    
    return magnitude.numpy()


def compute_time_mask(voiced, unvoiced, eps=1e-8):
    """
    Compute time-domain mask
    
    Formula: 20 * log(|voiced| / (|unvoiced| + eps))
    
    Args:
        voiced: Voiced audio signal (numpy array)
        unvoiced: Unvoiced audio signal (numpy array)
        eps: Small epsilon value to avoid division by zero
    
    Returns:
        Time-domain mask vector (numpy array, dtype=int8, range [-128, 127])
    """
    voiced_abs = np.abs(voiced)
    unvoiced_abs = np.abs(unvoiced) + eps
    
    ratio = voiced_abs / unvoiced_abs
    mask = 20 * np.log10(ratio + eps)
    
    # Clip values to [-128, 127] range for int8 storage
    mask = np.clip(mask, -128.0, 127.0)
    
    # Convert to int8 (char) to reduce file size
    return mask.astype(np.int8)


def compute_freq_mask(voiced, unvoiced, fft_size, hop_size, win_length, eps=1e-8):
    """
    Compute frequency-domain mask
    
    Formula: 20 * log(|voiced_stft| / (|unvoiced_stft| + eps))
    Then flatten: time first, then frequency (frequency from low to high for each time frame)
    
    Args:
        voiced: Voiced audio signal (numpy array)
        unvoiced: Unvoiced audio signal (numpy array)
        fft_size: FFT size
        hop_size: Hop size
        win_length: Window length
        eps: Small epsilon value to avoid division by zero
    
    Returns:
        Flattened frequency-domain mask vector (numpy array, dtype=int8, range [-128, 127])
    """
    # Compute STFT magnitude
    voiced_mag = stft_magnitude(voiced, fft_size, hop_size, win_length)
    unvoiced_mag = stft_magnitude(unvoiced, fft_size, hop_size, win_length)
    
    # Ensure same shape
    min_frames = min(voiced_mag.shape[0], unvoiced_mag.shape[0])
    voiced_mag = voiced_mag[:min_frames, :]
    unvoiced_mag = unvoiced_mag[:min_frames, :]
    
    # Compute mask: 20 * log(|voiced| / (|unvoiced| + eps))
    unvoiced_mag = unvoiced_mag + eps
    ratio = voiced_mag / unvoiced_mag
    mask = 20 * np.log10(ratio + eps)
    
    # Clip values to [-128, 127] range for int8 storage
    mask = np.clip(mask, -128.0, 127.0)
    
    # Flatten: time first, then frequency (frequency from low to high for each time frame)
    # Original shape: (n_frames, n_freq_bins)
    # Flatten to: (n_frames * n_freq_bins,)
    # Order: [f0_t0, f1_t0, ..., f_{M-1}_t0, f0_t1, f1_t1, ..., f_{M-1}_t1, ...]
    mask_flat = mask.flatten()  # Flatten in row-major order (time first, then frequency)
    
    # Convert to int8 (char) to reduce file size
    return mask_flat.astype(np.int8)


def process_file_pair(voiced_path, unvoiced_path, output_base_dir, sample_rate=16000, eps=1e-8):
    """
    Process a single voiced/unvoiced file pair and generate all mask vectors
    
    Args:
        voiced_path: Path to voiced audio file
        unvoiced_path: Path to unvoiced audio file
        output_base_dir: Base directory for output mask files
        sample_rate: Sample rate for audio loading
        eps: Small epsilon value
    
    Returns:
        success: Boolean indicating success
        error_msg: Error message string if failed, None if succeeded
    """
    try:
        # Load audio files
        voiced, _ = librosa.load(voiced_path, sr=sample_rate, mono=True)
        unvoiced, _ = librosa.load(unvoiced_path, sr=sample_rate, mono=True)
        
        # Ensure same length (take minimum)
        min_len = min(len(voiced), len(unvoiced))
        voiced = voiced[:min_len]
        unvoiced = unvoiced[:min_len]
        
        # Extract file ID from filename (e.g., "fileid_123.wav" -> "123")
        file_id = Path(voiced_path).stem.replace('fileid_', '')
        
        # 1. Time-domain mask
        time_mask = compute_time_mask(voiced, unvoiced, eps)
        time_mask_path = os.path.join(output_base_dir, 'time_mask', f'fileid_{file_id}.bin')
        os.makedirs(os.path.dirname(time_mask_path), exist_ok=True)
        # Save as raw binary data (no header)
        time_mask.tofile(time_mask_path)
        
        # 2. Frequency-domain mask with 512 FFT size
        # STFT config: fft_size=512, hop_size=50, win_length=240
        freq512_mask = compute_freq_mask(voiced, unvoiced, fft_size=512, hop_size=50, win_length=240, eps=eps)
        freq512_path = os.path.join(output_base_dir, 'freq512_mask', f'fileid_{file_id}.bin')
        os.makedirs(os.path.dirname(freq512_path), exist_ok=True)
        # Save as raw binary data (no header)
        freq512_mask.tofile(freq512_path)
        
        # 3. Frequency-domain mask with 1024 FFT size
        # STFT config: fft_size=1024, hop_size=120, win_length=600
        freq1024_mask = compute_freq_mask(voiced, unvoiced, fft_size=1024, hop_size=120, win_length=600, eps=eps)
        freq1024_path = os.path.join(output_base_dir, 'freq1024_mask', f'fileid_{file_id}.bin')
        os.makedirs(os.path.dirname(freq1024_path), exist_ok=True)
        # Save as raw binary data (no header)
        freq1024_mask.tofile(freq1024_path)
        
        # 4. Frequency-domain mask with 2048 FFT size
        # STFT config: fft_size=2048, hop_size=240, win_length=1200
        freq2048_mask = compute_freq_mask(voiced, unvoiced, fft_size=2048, hop_size=240, win_length=1200, eps=eps)
        freq2048_path = os.path.join(output_base_dir, 'freq2048_mask', f'fileid_{file_id}.bin')
        os.makedirs(os.path.dirname(freq2048_path), exist_ok=True)
        # Save as raw binary data (no header)
        freq2048_mask.tofile(freq2048_path)
        
        return True, None
        
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(
        description='Generate mask vectors from voiced/unvoiced audio pairs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --input_dir ./dns/training_set --output_dir ./dns/training_set/masks
  %(prog)s --input_dir ./dns/training_set --output_dir ./masks --sample_rate 16000
        """
    )
    
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input directory containing voiced/ and unvoiced/ subdirectories')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for mask files')
    parser.add_argument('--sample_rate', type=int, default=16000,
                       help='Sample rate for audio loading (default: 16000)')
    parser.add_argument('--eps', type=float, default=1e-8,
                       help='Epsilon value for numerical stability (default: 1e-8)')
    parser.add_argument('--pattern', type=str, default='fileid_*.wav',
                       help='File pattern to match (default: fileid_*.wav)')
    
    args = parser.parse_args()
    
    # Setup paths
    input_dir = Path(args.input_dir)
    voiced_dir = input_dir / 'voiced'
    unvoiced_dir = input_dir / 'unvoiced'
    output_dir = Path(args.output_dir)
    
    # Validate input directories
    if not voiced_dir.exists():
        print(f"Error: Voiced directory does not exist: {voiced_dir}")
        sys.exit(1)
    
    if not unvoiced_dir.exists():
        print(f"Error: Unvoiced directory does not exist: {unvoiced_dir}")
        sys.exit(1)
    
    # Get all voiced and unvoiced files
    voiced_files = sorted(list(voiced_dir.glob(args.pattern)))
    unvoiced_files = sorted(list(unvoiced_dir.glob(args.pattern)))
    
    if not voiced_files:
        print(f"Error: No voiced files found matching pattern '{args.pattern}' in {voiced_dir}")
        sys.exit(1)
    
    if not unvoiced_files:
        print(f"Error: No unvoiced files found matching pattern '{args.pattern}' in {unvoiced_dir}")
        sys.exit(1)
    
    # Create output directories
    for mask_type in ['time_mask', 'freq512_mask', 'freq1024_mask', 'freq2048_mask']:
        os.makedirs(output_dir / mask_type, exist_ok=True)
    
    print("=" * 70)
    print("Mask Vector Generation")
    print("=" * 70)
    print(f"Input directory:     {input_dir}")
    print(f"  - Voiced files:     {len(voiced_files)}")
    print(f"  - Unvoiced files:   {len(unvoiced_files)}")
    print(f"Output directory:     {output_dir}")
    print(f"Sample rate:          {args.sample_rate} Hz")
    print(f"Epsilon:             {args.eps}")
    print("=" * 70)
    print("Output structure:")
    print(f"  {output_dir}/")
    print(f"  ├── time_mask/")
    print(f"  ├── freq512_mask/")
    print(f"  ├── freq1024_mask/")
    print(f"  └── freq2048_mask/")
    print("=" * 70)
    
    # Match files by file ID
    voiced_dict = {}
    for f in voiced_files:
        file_id = f.stem.replace('fileid_', '')
        voiced_dict[file_id] = f
    
    unvoiced_dict = {}
    for f in unvoiced_files:
        file_id = f.stem.replace('fileid_', '')
        unvoiced_dict[file_id] = f
    
    # Find common file IDs
    common_ids = sorted(set(voiced_dict.keys()) & set(unvoiced_dict.keys()))
    
    if not common_ids:
        print("Error: No matching file IDs found between voiced and unvoiced directories")
        sys.exit(1)
    
    print(f"\nFound {len(common_ids)} matching file pairs")
    print("Processing...\n")
    
    # Process all file pairs
    success_count = 0
    fail_count = 0
    failed_files = []
    
    for file_id in tqdm(common_ids, desc="Processing files"):
        voiced_path = voiced_dict[file_id]
        unvoiced_path = unvoiced_dict[file_id]
        
        success, error_msg = process_file_pair(
            voiced_path, unvoiced_path, output_dir,
            sample_rate=args.sample_rate, eps=args.eps
        )
        
        if success:
            success_count += 1
        else:
            fail_count += 1
            failed_files.append((file_id, error_msg))
    
    # Print summary
    print("\n" + "=" * 70)
    print("Processing completed!")
    print(f"Success:            {success_count} files")
    print(f"Failed:             {fail_count} files")
    print("=" * 70)
    
    if failed_files:
        print("\nFailed files:")
        for file_id, error_msg in failed_files[:10]:  # Show first 10 failures
            print(f"  fileid_{file_id}: {error_msg}")
        if len(failed_files) > 10:
            print(f"  ... and {len(failed_files) - 10} more")


if __name__ == '__main__':
    main()
