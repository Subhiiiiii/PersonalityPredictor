# patch_imblearn.py
import sklearn.utils
from packaging import version

# Add the missing parse_version function
sklearn.utils.parse_version = version.parse