"""
file for defining constants used in raw_data_processor
"""

# ------------------------------------------------------------------------------------------------------------------- #
# sensor constants
# ------------------------------------------------------------------------------------------------------------------- #
# definition of valid sensors (for now only phone sensors)
ACC = 'ACC'
GYR = 'GYR'
MAG = 'MAG'
ROT = 'ROT'

VALID_SENSORS = [ACC, GYR, MAG, ROT]
IMU_SENSORS = [ACC, GYR, MAG]

# mapping of valid sensors to sensor filename
SENSOR_MAP = {ACC: 'ANDROID_ACCELEROMETER',
              GYR: 'ANDROID_GYROSCOPE',
              MAG: 'ANDROID_MAGNETIC_FIELD',
              ROT: 'ANDROID_ROTATION_VECTOR'}

# ------------------------------------------------------------------------------------------------------------------- #
# activity constants
# ------------------------------------------------------------------------------------------------------------------- #
# main activities
SIT = 'sitting'
STAND = 'standing'
CABINETS = 'cabinets'
STAIRS = 'stairs'
WALK = 'walking'

# sub-activities
SIT_SUB = 'sit'
STILL = 'still'
TALK = 'talk'
COFFEE = 'coffee'
FOLDERS = 'folders'
SLOW = 'slow'
MEDIUM = 'medium'
FAST = 'fast'
UP = 'up'
DOWN = 'down'

VALID_ACTIVITIES = [SIT, STAND, CABINETS, WALK, STAIRS]

ACTIVITY_MAP = {SIT: [f'_{SIT_SUB}'],
                STAND: [f'_{STILL}_1', f'_{TALK}', f'_{STILL}_2'],
                CABINETS: [f'_{COFFEE}', f'_{FOLDERS}'],
                WALK: [f'_{SLOW}', f'_{MEDIUM}', f'_{FAST}'],
                STAIRS: [f'_{UP}_1', f'_{DOWN}_1', f'_{UP}_2', f'_{DOWN}_2',
                         f'_{UP}_3', f'_{DOWN}_3', f'_{UP}_4', f'_{DOWN}_4']
                }

# activity main classes
CLASS_SIT = 0
CLASS_STAND = 1
CLASS_WALK = 2

MAIN_ACTIVITY_LABELS = [CLASS_SIT, CLASS_STAND, CLASS_WALK]

# activity sub-classes
CLASS_STAND_STILL = 3
CLASS_STAND_TALK = 4
CLASS_STAND_COFFEE = 5
CLASS_STAND_FOLDERS = 6
CLASS_WALK_SLOW = 7
CLASS_WALK_MEDIUM = 8
CLASS_WALK_FAST = 9
CLASS_WALK_STAIRS_UP = 10
CLASS_WALK_STAIRS_DOWN = 11

SUB_ACTIVITIES_STAND_LABELS = [CLASS_STAND_STILL, CLASS_STAND_TALK, CLASS_STAND_COFFEE, CLASS_STAND_FOLDERS]
SUB_ACTIVITIES_WALK_LABELS = [CLASS_WALK_SLOW, CLASS_WALK_MEDIUM, CLASS_WALK_FAST, CLASS_WALK_STAIRS_UP, CLASS_WALK_STAIRS_DOWN]


MAIN_CLASS_KEY = 'main_class'
ACTIVITY_MAIN_SUB_CLASS = \
    {SIT: {MAIN_CLASS_KEY: CLASS_SIT, SIT_SUB: CLASS_SIT, SIT: CLASS_SIT},  # Added 'sitting' as sub-activity key
     STAND: {MAIN_CLASS_KEY: CLASS_STAND, STILL: CLASS_STAND_STILL, TALK: CLASS_STAND_TALK, 
             'stand_still': CLASS_STAND_STILL, 'stand_conversing': CLASS_STAND_TALK},  # Added mBAN sub-activities
     CABINETS: {MAIN_CLASS_KEY: CLASS_STAND, COFFEE: CLASS_STAND_COFFEE, FOLDERS: CLASS_STAND_FOLDERS,
                'drink_coffee': CLASS_STAND_COFFEE, 'moving_objects': CLASS_STAND_FOLDERS},  # Added mBAN sub-activities
     WALK: {MAIN_CLASS_KEY: CLASS_WALK, SLOW: CLASS_WALK_SLOW, MEDIUM: CLASS_WALK_MEDIUM, FAST: CLASS_WALK_FAST,
            'walk_slow': CLASS_WALK_SLOW, 'walk_medium': CLASS_WALK_MEDIUM, 'walk_fast': CLASS_WALK_FAST},  # Added mBAN sub-activities
     STAIRS: {MAIN_CLASS_KEY: CLASS_WALK, UP: CLASS_WALK_STAIRS_UP, DOWN: CLASS_WALK_STAIRS_DOWN,
              'stairs_up': CLASS_WALK_STAIRS_UP, 'stairs_down': CLASS_WALK_STAIRS_DOWN}  # Added mBAN sub-activities
     }
# ------------------------------------------------------------------------------------------------------------------- #
# supported file types
# ------------------------------------------------------------------------------------------------------------------- #
CSV = '.csv'
NPY = '.npy'
TXT = '.txt'

VALID_FILE_TYPES = [CSV, NPY]

# ------------------------------------------------------------------------------------------------------------------- #
# output folder names
# ------------------------------------------------------------------------------------------------------------------- #
SEGMENTED_DATA_FOLDER = 'segmented_data'
EXTRACTED_FEATURES_FOLDER = 'extracted_features'

# ------------------------------------------------------------------------------------------------------------------- #
# json files and keys
# ------------------------------------------------------------------------------------------------------------------- #
SENSOR_COLS_JSON = 'numpy_columns.json'
LOADED_SENSORS_KEY = 'loaded_sensors'
CLASS_INSTANCES_JSON = 'class_instances.json'
FEATURE_COLS_KEY = 'feature_cols'
MAIN_LABEL_KEY = 'main_label'
SUB_LABEL_KEY = 'sub_label'

# ------------------------------------------------------------------------------------------------------------------- #
# random seed
# ------------------------------------------------------------------------------------------------------------------- #
RANDOM_SEED = 42

# ------------------------------------------------------------------------------------------------------------------- #
# mBAN specific constants
# ------------------------------------------------------------------------------------------------------------------- #

# mBAN MAC addresses for device identification
MBAN_MAC_ADDRESS = {
    '84FD27E506E8': 'mban',
    '588E81A24A27': 'mban',
    # Add more MAC addresses as needed
}

# mBAN sampling frequency
MBAN_FS = 1000

# mBAN OpenSignals file column indices (0-based)
# File structure: ["nSeq","DI","gEMG","gACC","gACC","gACC","pMAG","pMAG","pMAG"]
#                    0     1    2      3      4      5      6      7      8
MBAN_NSEQ_COL = 0      # nSeq column index
MBAN_X_ACC_COL = 3     # X accelerometer column index (first gACC)
MBAN_Y_ACC_COL = 4     # Y accelerometer column index (second gACC)
MBAN_Z_ACC_COL = 5     # Z accelerometer column index (third gACC)

# mBAN column names
MBAN_NSEQ = 'nSeq'
MBAN_X_ACC = 'x_ACC'
MBAN_Y_ACC = 'y_ACC'
MBAN_Z_ACC = 'z_ACC'