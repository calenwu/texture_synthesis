#!/bin/bash

# Disable CPU frequency scaling boost
echo 0 > /sys/devices/system/cpu/cpufreq/boost

# Set CPU governor to performance for all cores
for i in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
do
  echo performance > $i
done

# Disable CPU cores 16-31 (hyperthreading cores)
for i in {16..31}; do
  echo 0 > /sys/devices/system/cpu/cpu$i/online
done

# Disable address space randomization
echo 0 > /proc/sys/kernel/randomize_va_space

# Setup shielding for CPU cores 12-15
sudo cset shield -c 12-15 -k on
