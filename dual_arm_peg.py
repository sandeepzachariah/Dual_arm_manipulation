import pybullet as p
import pybullet_data
import time
import numpy as np

# --- Configuration Constants ---
# Coordinates are relative to the world frame [x, y, z]
PEG_START_POS = [0.5,0,0.65]   # Target position for the peg
HOLE_HOLD_POS = [-0.3, 0.0, 0.65]  # Position where the slave arm holds the board

# Peg/Hole dimensions (conceptual misalignment for search)
PEG_INSERT_DEPTH = 0.05
MAX_MISALIGNMENT = 0.015
SEARCH_SPIRAL_RADIUS = 0.005
SPIRAL_STEPS = 50

# --- Helper Functions ---

def load_panda(client_id, pos, ori, arm_index):
    """Loads a Franka Panda arm and sets up its properties."""
    robot_id = p.loadURDF("franka_panda/panda.urdf", pos, ori, useFixedBase=True, physicsClientId=client_id)
    
    # Identify key link indices
    end_effector_index = 11  # panda_link7
    gripper_index = 10     # panda_link8 (for visualization/kinematics reference)
    
    # Enable torque control for position control (standard PyBullet method)
    num_joints = p.getNumJoints(robot_id, client_id)
    joint_indices = [i for i in range(num_joints) if p.getJointInfo(robot_id, i, client_id)[2] != p.JOINT_FIXED]
    
    print(f"Loaded Panda Arm {arm_index}. ID: {robot_id}")
    return robot_id, end_effector_index, joint_indices



def ik_control(robot_id, end_effector_link, target_pos, target_ori, joint_indices, client_id):
    """Calculates IK and sends joint position commands."""
    
    # Calculate desired joint positions
    joint_poses = p.calculateInverseKinematics(
        bodyUniqueId=robot_id,
        endEffectorLinkIndex=end_effector_link,
        targetPosition=target_pos,
        targetOrientation=target_ori,
        maxNumIterations=20,
        residualThreshold=1e-4,
        physicsClientId=client_id
    )

    # Set joint motor control
    p.setJointMotorControlArray(
        bodyUniqueId=robot_id,
        jointIndices=joint_indices,
        controlMode=p.POSITION_CONTROL,
        targetPositions=joint_poses,
        physicsClientId=client_id
    )
    return joint_poses

def run_task():
    # --- Setup PyBullet Environment ---
    client = p.connect(p.GUI) # Or p.DIRECT for faster training
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1/240.0) # Simulation time step
    
    # Load environment
    p.loadURDF("plane.urdf", [0, 0, 0])
    p.loadURDF("table/table.urdf", [0, 0, 0], [0, 0, 0, 1])

    # --- Load Dual Panda Arms ---
    # Arm 1 (Master/Peg Arm) - Right side
    R_ID, R_EE_LINK, R_JOINTS = load_panda(client, [0, 0.4, 0.6], p.getQuaternionFromEuler([0, 0, 0]), 1)
    # Arm 2 (Slave/Hole Arm) - Left side
    L_ID, L_EE_LINK, L_JOINTS = load_panda(client, [0, -0.4, 0.6], p.getQuaternionFromEuler([0, 0, np.pi]), 2)
    
    # Load objects (simplified for demonstration)
    #peg_id, hole_id = load_peg_and_hole(client)
    # peg_box = p.loadURDF("cube.urdf", PEG_START_POS, globalScaling=0.04) # Mock Peg
    # hole_board = p.loadURDF("tray/traybox.urdf", HOLE_HOLD_POS, globalScaling=0.15) # Mock Hole/Board
    peg_id = p.loadURDF("assests/peg.urdf", PEG_START_POS, p.getQuaternionFromEuler([0,0,0]), globalScaling=0.001)
    board_id = p.loadURDF("assests/block_hole.urdf", HOLE_HOLD_POS, p.getQuaternionFromEuler([0,0,0]), globalScaling=0.001)    
    # # Set common target orientation (pointing straight down)
    peg_ori = p.getQuaternionFromEuler([np.pi, 0, 0])
    board_ori = p.getQuaternionFromEuler([0, 0, 0])
    
    print("\n--- Phase 1: Pre-Contact Motion and Grasp ---")
    time.sleep(5)
    # 1. Slave Arm grasps and positions the board (Hole)
    # Target pose slightly above the board
    L_PRE_GRASP = [HOLE_HOLD_POS[0], HOLE_HOLD_POS[1], HOLE_HOLD_POS[2] + 0.1]
    L_PRE_GRAPS = [1,1,1]
    ik_control(L_ID, L_EE_LINK, L_PRE_GRASP, board_ori, L_JOINTS, client)
    
    # 2. Master Arm grasps and positions the peg
    R_PRE_GRASP = [PEG_START_POS[0], PEG_START_POS[1], PEG_START_POS[2] + 0.1]
    R_PRE_GRASP = [-1,-1,1]
    ik_control(R_ID, R_EE_LINK, R_PRE_GRASP, peg_ori, R_JOINTS, client)

    # Simple grasp simulation (requires custom gripper logic, omitted here for simplicity)
    # In a real project, you'd command gripper closure here.
    time.sleep(10)
    # Move both arms to the cooperative start position (just above contact)
    start_z = HOLE_HOLD_POS[2] + 0.2
    R_COOP_POS = [HOLE_HOLD_POS[0] + 0.05, HOLE_HOLD_POS[1], start_z] # Peg position
    L_COOP_POS = [HOLE_HOLD_POS[0], HOLE_HOLD_POS[1], start_z]         # Hole position (held by slave arm)
    
    test_L_POS = [HOLE_HOLD_POS[0], HOLE_HOLD_POS[1], 0.8]
    test_R_POS = [PEG_START_POS[0], PEG_START_POS[1], 0.8]
    # for _ in range(200):
    #     # Master Arm: move peg to insertion start position
    #     ik_control(R_ID, R_EE_LINK, R_COOP_POS, peg_ori, R_JOINTS, client)
    #     # Slave Arm: hold board steady
    #     ik_control(L_ID, L_EE_LINK, L_COOP_POS, board_ori, L_JOINTS, client)
    #     p.stepSimulation()
    
    # print("--- Phase 2: Coordinated Insertion (Simulated Compliance) ---")
    
    # # --- Coordinated Control Logic (The Core Project Area) ---
    # current_peg_pos = R_COOP_POS[:]
    
    # # Simulate initial misalignment (where the peg misses the hole center)
    # misalignment_x = MAX_MISALIGNMENT * np.random.uniform(-1, 1)
    # misalignment_y = MAX_MISALIGNMENT * np.random.uniform(-1, 1)
    # current_peg_pos[0] += misalignment_x
    # current_peg_pos[1] += misalignment_y

    
    # # Target Z position (Insertion depth)
    # target_z = R_COOP_POS[2] - PEG_INSERT_DEPTH
    
    
    # # Simple downward motion to find contact
    # print("-> 2a: Initial Descent")
    # while current_peg_pos[2] > target_z + 0.02:
    #     current_peg_pos[2] -= 0.001
        
    #     # Master Arm control
    #     ik_control(R_ID, R_EE_LINK, current_peg_pos, peg_ori, R_JOINTS, client)
        
    #     # Slave Arm (Holding the hole) - Stays fixed
    #     ik_control(L_ID, L_EE_LINK, L_COOP_POS, board_ori, L_JOINTS, client)
        
    #     # Simulate check for contact (or F/T sensor reading in real code)
    #     # In this conceptual version, we just step until we are close to insertion depth
    #     p.stepSimulation()
    #     time.sleep(1/240.0)

    # print("-> 2b: Compliant Search/Correction Phase")
    
    # # Simulate the "search" using a spiral trajectory around the expected center
    # # This simulates the corrective motion that Force Control would dictate
    
    # # Current (misaligned) position
    # search_center_x, search_center_y = current_peg_pos[0], current_peg_pos[1]
    
    # for i in range(SPIRAL_STEPS):
    #     # Simple spiral pattern motion logic
    #     theta = i * np.pi / 4.0
    #     r = (i / SPIRAL_STEPS) * SEARCH_SPIRAL_RADIUS
        
    #     # Apply correctional shift (the essence of "compliance")
    #     current_peg_pos[0] = search_center_x + r * np.cos(theta)
    #     current_peg_pos[1] = search_center_y + r * np.sin(theta)
        
    #     # Master Arm performs the corrective motion
    #     ik_control(R_ID, R_EE_LINK, current_peg_pos, peg_ori, R_JOINTS, client)
        
    #     # Slave Arm holds position rigidly
    #     ik_control(L_ID, L_EE_LINK, L_COOP_POS, board_ori, L_JOINTS, client)
        
    #     # Draw the search trajectory (conceptual)
    #     p.addUserDebugLine(
    #         lineFromXYZ=current_peg_pos,
    #         lineToXYZ=[current_peg_pos[0], current_peg_pos[1], current_peg_pos[2] - 0.01],
    #         lineColorRGB=[1, 0, 0],
    #         lineWidth=2,
    #         lifeTime=0.1
    #     )
        
    #     # Simulate small, final insertion when close to the target Z
    #     if current_peg_pos[2] > target_z:
    #         current_peg_pos[2] -= 0.0002
            
    #     p.stepSimulation()
    #     time.sleep(1/240.0)
    
    print("\n--- Task Complete (Simulated) ---")
    
    # Hold final position
    time.sleep(20)
    p.disconnect()

if __name__ == '__main__':
    run_task()
