#!/usr/bin/env python3
"""
Test script to demonstrate data caching functionality
Shows speed improvement when using cached data vs. fresh downloads
"""

from mortality_projection_system import RealDataDownloader
import time
import os
import shutil

def demo_caching():
    """Demonstrate the caching functionality"""
    print("🚀 Data Caching Demo")
    print("=" * 60)
    
    # Clean up any existing cache for fresh demo
    if os.path.exists('data_cache'):
        shutil.rmtree('data_cache')
        print("🧹 Cleared existing cache for fresh demo")
    
    print("\n📥 First Run: Downloading fresh data from internet...")
    print("-" * 60)
    
    # Initialize downloader with caching enabled
    downloader = RealDataDownloader(use_cache=True, cache_dir='data_cache')
    
    # Measure first download
    start_time = time.time()
    mortality_data = downloader.download_hmd_data()
    first_time = time.time() - start_time
    
    print(f"⏱️  First download: {first_time:.2f} seconds")
    print(f"📊 Loaded: {len(mortality_data.ages)} ages, {len(mortality_data.years)} years")
    
    print("\n💾 Second Run: Loading from cache...")
    print("-" * 60)
    
    # Measure cache load
    start_time = time.time()
    cached_data = downloader.download_hmd_data()
    cache_time = time.time() - start_time
    
    print(f"⚡ Cache load: {cache_time:.2f} seconds")
    print(f"📊 Loaded: {len(cached_data.ages)} ages, {len(cached_data.years)} years")
    
    # Calculate improvement
    speedup = first_time / cache_time if cache_time > 0 else float('inf')
    
    print("\n🎯 Results Summary:")
    print("=" * 60)
    print(f"📈 Speed improvement: {speedup:.1f}x faster with cache")
    print(f"⏰ Time saved: {first_time - cache_time:.2f} seconds")
    
    # Show cache contents
    print(f"\n💾 Cache Contents (data_cache/):")
    if os.path.exists('data_cache'):
        for file in sorted(os.listdir('data_cache')):
            if file.endswith('.pkl'):
                file_path = os.path.join('data_cache', file)
                size_kb = os.path.getsize(file_path) / 1024
                age_minutes = (time.time() - os.path.getmtime(file_path)) / 60
                print(f"  📁 {file} ({size_kb:.1f} KB, {age_minutes:.1f} min old)")
    
    print("\n✅ Caching Demo Complete!")
    print("🎉 Future dashboard launches will be much faster!")

if __name__ == "__main__":
    demo_caching()