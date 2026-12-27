print("Testing eccodes...")
import eccodes
print("eccodes imported successfully")
print("Version:", eccodes.__version__)

# Try to actually find the native library
try:
    import eccodes._eccodes
    print("Native eccodes binding loaded successfully")
except Exception as e:
    print("FAILED to load native binding:", e)