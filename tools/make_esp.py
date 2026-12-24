#!/usr/bin/env python3
"""Build a FAT16 EFI System Partition image containing
EFI/BOOT/BOOTX64.EFI, without mtools/mkfs.vfat. Deterministic:
fixed timestamps and layout, so identical inputs give identical
images. Usage: make_esp.py <BOOTX64.EFI> <esp.img>"""
import struct
import sys

SECTOR = 512
TOTAL_SECTORS = 65536          # 32 MiB
SPC = 4                        # sectors per cluster (2 KiB)
RESERVED = 1
FATS = 2
ROOT_ENTRIES = 512
ROOT_SECTORS = ROOT_ENTRIES * 32 // SECTOR


def fat_sectors():
    fat = 1
    while True:
        data = TOTAL_SECTORS - RESERVED - ROOT_SECTORS - FATS * fat
        clusters = data // SPC
        need = ((clusters + 2) * 2 + SECTOR - 1) // SECTOR
        if need <= fat:
            return fat, clusters
        fat = need


def dir_entry(name, attr, cluster, size):
    e = bytearray(32)
    e[0:11] = name
    e[11] = attr
    # fixed date/time: 2026-12-24 00:00:00 (deterministic builds)
    struct.pack_into("<H", e, 14, 0)                       # ctime
    struct.pack_into("<H", e, 16, (46 << 9) | (12 << 5) | 24)  # cdate
    struct.pack_into("<H", e, 18, (46 << 9) | (12 << 5) | 24)  # adate
    struct.pack_into("<H", e, 22, 0)                       # mtime
    struct.pack_into("<H", e, 24, (46 << 9) | (12 << 5) | 24)  # mdate
    struct.pack_into("<H", e, 26, cluster)
    struct.pack_into("<I", e, 28, size)
    return bytes(e)


def main():
    efi_path, out_path = sys.argv[1], sys.argv[2]
    payload = open(efi_path, "rb").read()
    fat_secs, clusters = fat_sectors()
    assert 4085 <= clusters < 65525, f"not FAT16 range: {clusters}"
    img = bytearray(TOTAL_SECTORS * SECTOR)

    # Boot sector / BPB
    bs = bytearray(SECTOR)
    bs[0:3] = b"\xeb\x3c\x90"
    bs[3:11] = b"NOEMA   "
    struct.pack_into("<H", bs, 11, SECTOR)
    bs[13] = SPC
    struct.pack_into("<H", bs, 14, RESERVED)
    bs[16] = FATS
    struct.pack_into("<H", bs, 17, ROOT_ENTRIES)
    struct.pack_into("<H", bs, 19, 0)                      # total16
    bs[21] = 0xF8
    struct.pack_into("<H", bs, 22, fat_secs)
    struct.pack_into("<H", bs, 24, 63)
    struct.pack_into("<H", bs, 26, 255)
    struct.pack_into("<I", bs, 28, 0)                      # hidden
    struct.pack_into("<I", bs, 32, TOTAL_SECTORS)
    bs[36] = 0x80
    bs[38] = 0x29
    struct.pack_into("<I", bs, 39, 0x4E4F454D)             # volume id 'NOEM'
    bs[43:54] = b"NOEMA ESP  "
    bs[54:62] = b"FAT16   "
    bs[510:512] = b"\x55\xaa"
    img[0:SECTOR] = bs

    fat_off = RESERVED * SECTOR
    root_off = (RESERVED + FATS * fat_secs) * SECTOR
    data_off = root_off + ROOT_SECTORS * SECTOR
    cluster_bytes = SPC * SECTOR

    def cluster_offset(c):
        return data_off + (c - 2) * cluster_bytes

    # Allocate: cluster 2 = EFI dir, 3 = BOOT dir, 4.. = file
    file_clusters = (len(payload) + cluster_bytes - 1) // cluster_bytes
    fat = [0] * (clusters + 2)
    fat[0] = 0xFFF8
    fat[1] = 0xFFFF
    fat[2] = 0xFFFF
    fat[3] = 0xFFFF
    for i in range(file_clusters):
        c = 4 + i
        fat[c] = c + 1 if i + 1 < file_clusters else 0xFFFF
    fat_bytes = struct.pack("<%dH" % len(fat), *fat)
    for f in range(FATS):
        start = fat_off + f * fat_secs * SECTOR
        img[start:start + len(fat_bytes)] = fat_bytes

    # Root directory: EFI/
    img[root_off:root_off + 32] = dir_entry(b"EFI        ", 0x10, 2, 0)
    # EFI/: . .. BOOT/
    efi_dir = cluster_offset(2)
    img[efi_dir:efi_dir + 32] = dir_entry(b".          ", 0x10, 2, 0)
    img[efi_dir + 32:efi_dir + 64] = dir_entry(b"..         ", 0x10, 0, 0)
    img[efi_dir + 64:efi_dir + 96] = dir_entry(b"BOOT       ", 0x10, 3, 0)
    # EFI/BOOT/: . .. BOOTX64.EFI
    boot_dir = cluster_offset(3)
    img[boot_dir:boot_dir + 32] = dir_entry(b".          ", 0x10, 3, 0)
    img[boot_dir + 32:boot_dir + 64] = dir_entry(b"..         ", 0x10, 2, 0)
    img[boot_dir + 64:boot_dir + 96] = dir_entry(
        b"BOOTX64 EFI", 0x20, 4, len(payload))
    # File data
    start = cluster_offset(4)
    img[start:start + len(payload)] = payload

    with open(out_path, "wb") as fh:
        fh.write(img)
    print(f"esp: {out_path} 32 MiB FAT16, BOOTX64.EFI {len(payload)} bytes")


if __name__ == "__main__":
    main()
