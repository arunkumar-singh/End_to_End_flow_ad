



import numpy as np
import torch
import torch.nn as nn 
import torch.nn.functional as F

# Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.set_default_dtype(torch.float32)

# GPU Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



class PointNet(nn.Module):
	def __init__(self, inp_channel, emb_dims, output_channels=20):
		super(PointNet, self).__init__()
		self.conv1 = nn.Conv1d(inp_channel, 64, kernel_size=1, bias=False) # input_channel = 3
		self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
		self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
		self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
		self.conv5 = nn.Conv1d(128, emb_dims, kernel_size=1, bias=False)
		self.bn1 = nn.BatchNorm1d(64)
		self.bn2 = nn.BatchNorm1d(64)
		self.bn3 = nn.BatchNorm1d(64)
		self.bn4 = nn.BatchNorm1d(128)
		self.bn5 = nn.BatchNorm1d(emb_dims)
		self.linear1 = nn.Linear(emb_dims, 256, bias=False)
		self.bn6 = nn.BatchNorm1d(256)
		self.dp1 = nn.Dropout()
		self.linear2 = nn.Linear(256, output_channels)
	
	def forward(self, x):
		x = F.relu(self.bn1(self.conv1(x)))
		x = F.relu(self.bn2(self.conv2(x)))
		x = F.relu(self.bn3(self.conv3(x)))
		x = F.relu(self.bn4(self.conv4(x)))
		x = F.relu(self.bn5(self.conv5(x)))
		x = F.adaptive_max_pool1d(x, 1).squeeze(dim=-1)
		x = F.relu(self.bn6(self.linear1(x)))
		x = self.dp1(x)
		x = self.linear2(x)
		return x




class CNNTrajectoryEmbedder(nn.Module):
	"""
	A 1D CNN for embedding trajectories into a fixed-size vector.

	This network is designed to process trajectories where each trajectory is
	an m x n array. It treats 'm' as the number of channels (features) and
	'n' as the sequence length (time).

	The architecture consists of a series of convolutional blocks followed by
	global average pooling and a final MLP head.
	"""
	def __init__(self,
				 in_channels: int,
				 embedding_dim: int,
				 channel_list: list = [64, 128, 256],
				 kernel_size: int = 3,
				 use_pooling: bool = True):
		"""
		Initializes the CNNTrajectoryEmbedder.

		Args:
			in_channels (int): The number of features in the input trajectory (m).
			embedding_dim (int): The dimension of the final output embedding.
			channel_list (list): A list of integers specifying the number of
								 output channels for each convolutional block.
								 The length of the list determines the depth.
			kernel_size (int): The size of the convolutional kernel.
			use_pooling (bool): If True, adds a MaxPool1d layer after each
								convolutional block to downsample the sequence.
		"""
		super().__init__()
		
		layers = []
		current_channels = in_channels

		# --- 1. Convolutional Backbone ---
		for out_channels in channel_list:
			block = []
			block.append(nn.Conv1d(in_channels=current_channels,
								   out_channels=out_channels,
								   kernel_size=kernel_size,
								   padding='same')) # 'same' padding keeps length constant
			block.append(nn.BatchNorm1d(out_channels))
			block.append(nn.SiLU()) # SiLU (Swish) is a modern, effective activation
			
			if use_pooling:
				# Downsample the time dimension by a factor of 2
				block.append(nn.MaxPool1d(kernel_size=2, stride=2))
			
			layers.append(nn.Sequential(*block))
			current_channels = out_channels

		self.conv_backbone = nn.Sequential(*layers)

		# --- 2. Global Pooling Layer ---
		# This will pool over the entire time dimension, resulting in a
		# fixed-size output regardless of the initial trajectory length.
		self.pooling = nn.AdaptiveAvgPool1d(1)

		# --- 3. Final MLP Head ---
		# Projects the pooled features to the final embedding dimension.
		self.mlp_head = nn.Sequential(
			nn.Linear(current_channels, current_channels // 2),
			nn.SiLU(),
			nn.Linear(current_channels // 2, embedding_dim)
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""
		Forward pass of the embedder.

		Args:
			x (torch.Tensor): Input batch of trajectories.
							  Shape: (Batch, Features, Time) -> (B, m, n)

		Returns:
			torch.Tensor: The embedding vector for each trajectory.
						  Shape: (Batch, embedding_dim)
		"""
		# 1. Pass through convolutional backbone
		# x shape: (B, m, n)
		x = self.conv_backbone(x)
		# x shape after convs: (B, last_channel, n_reduced)

		# 2. Apply global average pooling
		x = self.pooling(x)
		# x shape after pooling: (B, last_channel, 1)

		# 3. Flatten for the MLP head
		x = x.squeeze(-1) # Remove the last dimension of size 1
		# x shape after squeeze: (B, last_channel)

		# 4. Pass through the final MLP head
		embedding = self.mlp_head(x)
		# embedding shape: (B, embedding_dim)
		
		return embedding


class MLP(nn.Module):
	def __init__(self, inp_dim, hidden_dim, out_dim):
		super(MLP, self).__init__()
		
		# MC Dropout Architecture
		self.mlp = nn.Sequential(
			nn.Linear(inp_dim, hidden_dim),
			# nn.BatchNorm1d(hidden_dim),
			nn.LayerNorm(hidden_dim),
			nn.ReLU(),

			nn.Linear(hidden_dim, hidden_dim),
			# nn.BatchNorm1d(hidden_dim),
			nn.LayerNorm(hidden_dim),
			nn.ReLU(),
			
			nn.Linear(hidden_dim, out_dim),
		)
	
	def forward(self, x):
		out = self.mlp(x)
		return out
	

class CustomGRULayer(nn.Module):
	def __init__(self, input_size, hidden_size, output_size):
		"""
		Custom GRU layer with output transformation for single sequence element
		
		Args:
			input_size (int): Size of input features
			hidden_size (int): Size of hidden state in GRU
			output_size (int): Size of the output after transformation
		"""
		super(CustomGRULayer, self).__init__()
		
		# GRU cell for processing input
		self.gru_cell = nn.GRUCell(input_size, hidden_size)
		
		# Transformation layer to generate output from hidden state
		self.output_transform = nn.Sequential(
			nn.Linear(hidden_size, hidden_size),
			nn.Tanh(),
			nn.Linear(hidden_size, output_size)
		)
		
		self.hidden_size = hidden_size
		
	def forward(self, x, h_t):
		"""
		Forward pass through the GRU layer
		
		Args:
			x (torch.Tensor): Input tensor of shape [batch_size, input_size]
			context_vector (torch.Tensor): Context vector to initialize hidden state
										 Shape: [batch_size, hidden_size]
		
		Returns:
			tuple: (output, hidden_state)
				- output: tensor of shape [batch_size, output_size]
				- hidden_state: tensor of shape [batch_size, hidden_size]
		"""
		# Initialize hidden state with context vector
		# h_t = context_vector
		
		# Update hidden state with GRU cell
		h_t = self.gru_cell(x, h_t)
		
		# Transform hidden state to generate output
		g_t = self.output_transform(h_t)
		
		return g_t, h_t


class GRU_Hidden_State(nn.Module):
	def __init__(self, inp_dim, hidden_dim, out_dim):
		super(GRU_Hidden_State, self).__init__()
		
		# MC Dropout Architecture
		self.mlp = nn.Sequential(
			nn.Linear(inp_dim, hidden_dim),
			nn.BatchNorm1d(hidden_dim),
			nn.ReLU(),

			nn.Linear(hidden_dim, hidden_dim),
			nn.BatchNorm1d(hidden_dim),
			nn.ReLU(),
			
			nn.Linear(hidden_dim, out_dim),
		)
	
	def forward(self, x):
		out = self.mlp(x)
		return out




class flow_guidance(nn.Module):
	
	def __init__(self, P, Pdot, Pddot, num_batch, t_fin, num_obs, cnn_emb, mlp_state, mlp_pred, point_net, gru_context, gru_init):
	
		super(flow_guidance, self).__init__()
	
		# P Matrices
		self.P = P.to(device)
		self.Pdot = Pdot.to(device)
		self.Pddot = Pddot.to(device)
		self.cnn_emb = cnn_emb
		self.mlp_state = mlp_state 
		self.mlp_pred = mlp_pred
		self.point_net = point_net
		self.gru_context = gru_context
		self.gru_init = gru_init
				
		# No. of Variables
		self.nvar = P.size(dim = 1)
		self.num = P.size(dim = 0)
		self.num_batch = num_batch
		self.num_obs = num_obs
		self.num_circles = 3
		self.num_obs_constraints = self.num_obs*self.num_circles*self.num

		self.A_eq_x = torch.vstack([self.P[0], self.Pdot[0], self.Pddot[0] ]  )
		self.A_eq_y = torch.vstack([self.P[0], self.Pdot[0], self.Pddot[0]  ]  )
  
		self.A_projection = torch.eye(self.nvar, device = device)
		# self.A_projection = P

		# self.a_obs = 6.00
		# self.b_obs = 3.20
		self.a_ego = 2.35 
		self.b_ego = 1.2
		self.margin_longitudinal = 0.02
		self.margin_lateral = 0.02
		self.kappa_max = 0.3
		
		# Parameters
		  
		self.rho_obs = 1.0
		self.rho_ineq = 1.0
		self.rho_projection = 1.0
		self.rho_lane = 1


		self.v_min = 0.001
		self.v_max = 18

		self.a_max = 6.0
		 
		self.A_obs = torch.tile(self.P, (self.num_obs*self.num_circles, 1))
		
		self.A_vel = self.Pdot
		self.A_acc = self.Pddot
		# self.A_projection = torch.eye(self.nvar, device = device)
		self.A_lane = torch.vstack((self.P, -self.P))
		
		self.A_v_des = self.Pdot   
		self.A_y_des = self.P

		self.maxiter = 20 # 20
  
		self.t_fin = t_fin
		
		self.tot_time = torch.linspace(0, t_fin, self.num, device=device)
		########################################
		
  		# RCL Loss
		self.rcl_loss = nn.MSELoss()
		self.soft = nn.Softplus()
		self.compute_obs_trajectories_batch = torch.vmap(self.compute_obs_trajectories, in_dims = (0, 0, 0, 0, 0, 0, 0 )  )
		self.compute_obs_ellipse_batch = torch.vmap(self.compute_obs_ellipse, in_dims = (0, 0 )  )
		self.eps = 0.0001
		
	def compute_boundary_layer_optim(self, init_state_ego):
	 
		x_init_vec = init_state_ego[:, 0].reshape(self.num_batch, 1) 
		y_init_vec = init_state_ego[:, 1].reshape(self.num_batch, 1) 
  
		vx_init_vec = init_state_ego[:, 2].reshape(self.num_batch, 1)
		vy_init_vec = init_state_ego[:, 3].reshape(self.num_batch, 1)
  
		ax_init_vec = init_state_ego[:, 4].reshape(self.num_batch, 1)
		ay_init_vec = init_state_ego[:, 5].reshape(self.num_batch, 1)
  
		
		b_eq_x = torch.hstack([x_init_vec, vx_init_vec, ax_init_vec ])
		b_eq_y = torch.hstack([y_init_vec, vy_init_vec, ay_init_vec ])
	
		return b_eq_x, b_eq_y	
	

	def compute_obs_trajectories(self, x_obs, y_obs, psi_obs, dim_x_obs, dim_y_obs, vx_obs, vy_obs):
	 
		x_obs_traj = (x_obs + vx_obs * self.tot_time[:, None]).T # num_obs x num
		y_obs_traj = (y_obs + vy_obs * self.tot_time[:, None]).T
		
		psi_obs_traj = torch.tile(psi_obs, (self.num,1)).T # num_obs x num
		
		x_obs_circles, y_obs_circles, psi_obs_circles = self.split(x_obs_traj, y_obs_traj, psi_obs_traj, dim_x_obs, dim_y_obs)
		x_obs_circles = x_obs_circles.reshape(self.num_obs*self.num*self.num_circles)
		y_obs_circles = y_obs_circles.reshape(self.num_obs*self.num*self.num_circles)
		psi_obs_circles = psi_obs_circles.reshape(self.num_obs*self.num*self.num_circles)
		
		return x_obs_circles.float(), y_obs_circles.float(), psi_obs_circles.float()
	

	def split(self, x_obs_traj, y_obs_traj, psi_obs_traj, dim_x_obs, dim_y_obs):
	 
		dist_centre = self.compute_centres(dim_x_obs, dim_y_obs) # num_obs x num_circles x num
				
		psi_obs_traj = torch.tile(psi_obs_traj,(self.num_circles,)).reshape(self.num_obs,self.num_circles,-1)
		x_obs_traj = torch.tile(x_obs_traj,(self.num_circles,)).reshape(self.num_obs,self.num_circles,-1)
		y_obs_traj = torch.tile(y_obs_traj,(self.num_circles,)).reshape(self.num_obs,self.num_circles,-1)

		x_temp = dist_centre*torch.cos(psi_obs_traj)
		y_temp = dist_centre*torch.sin(psi_obs_traj)

		x_obs_circles = x_obs_traj + x_temp
		y_obs_circles = y_obs_traj + y_temp

		x_obs_circles = x_obs_circles.reshape(self.num_circles*self.num_obs,-1)
		y_obs_circles = y_obs_circles.reshape(self.num_circles*self.num_obs,-1)
	   
		return x_obs_circles,y_obs_circles,psi_obs_traj.reshape(self.num_circles*self.num_obs,-1)

	def compute_centres(self,dim_x_obs, dim_y_obs):
	 
		r1 = torch.zeros(self.num_obs, device= device)
		r2 = (dim_x_obs-dim_y_obs)/2 
		r3 = -(dim_x_obs-dim_y_obs)/2 

		dist_centre = torch.vstack((r1, r2, r3)).T # num_obs x num_circles
		# dist_centre = torch.tile(dist_centre,(self.num,))
  
		# print(dist_centre.size())
  
		dist_centre = torch.tile(dist_centre,(self.num,)).reshape(self.num_obs,self.num,-1).permute(0,2,1) # num_obs x num_circles x num
  
		return dist_centre
	
	def compute_obs_ellipse(self,dim_x_obs, dim_y_obs):
		radius = dim_y_obs/2 
		a_obs_1 = self.a_ego + radius + self.margin_longitudinal
		b_obs_1 = self.b_ego + radius + self.margin_lateral

		a_obs = torch.tile(a_obs_1,(self.num_circles,1)).T.reshape(self.num_circles*self.num_obs)
		b_obs = torch.tile(b_obs_1,(self.num_circles,1)).T.reshape(self.num_circles*self.num_obs)

		a_obs_1 = a_obs
		b_obs_1 = b_obs

		a_obs = torch.tile(a_obs,(self.num,1)).T.reshape(self.num_circles*self.num_obs*self.num)
		b_obs = torch.tile(b_obs,(self.num,1)).T.reshape(self.num_circles*self.num_obs*self.num)

		return a_obs,b_obs
	

	def compute_dual_res_static_obs(self, b_obs_x_prev, b_obs_x, b_obs_y, b_obs_y_prev):

		b_diff_x = b_obs_x_prev-b_obs_x

		b_diff_y = b_obs_y_prev-b_obs_y
		
		dual_res_obs_x = self.rho_obs*torch.mm(self.A_obs.T, b_diff_x.T).T 
		dual_res_obs_y = self.rho_obs*torch.mm(self.A_obs.T, b_diff_y.T).T 
		

		return dual_res_obs_x, dual_res_obs_y
	
	def compute_dual_res_dynamic_obs(self, b_obs_x_dynamic_prev, b_obs_x_dynamic, b_obs_y_dynamic, b_obs_y_dynamic_prev):

		b_diff_x = b_obs_x_dynamic_prev-b_obs_x_dynamic
		b_diff_y = b_obs_y_dynamic_prev-b_obs_y_dynamic
		
		dual_res_obs_x_dynamic = self.rho_obs*torch.mm(self.A_obs_dynamic.T, b_diff_x.T).T
		dual_res_obs_y_dynamic = self.rho_obs*torch.mm(self.A_obs_dynamic.T, b_diff_y.T).T
		 

		return dual_res_obs_x_dynamic, dual_res_obs_y_dynamic 
	
	
	
	def compute_dual_res_vel(self, b_vx_ineq_prev, b_vx_ineq, b_vy_ineq_prev, b_vy_ineq):

		b_diff_x = b_vx_ineq_prev-b_vx_ineq 
		b_diff_y = b_vy_ineq_prev-b_vy_ineq

		dual_res_vx = self.rho_ineq*torch.mm(self.A_vel.T, b_diff_x.T).T 
		dual_res_vy = self.rho_ineq*torch.mm(self.A_vel.T, b_diff_y.T).T 
		

		return dual_res_vx, dual_res_vy 
	

	
	def compute_dual_res_acc(self, b_ax_ineq_prev, b_ax_ineq, b_ay_ineq_prev, b_ay_ineq):

		b_diff_x = b_ax_ineq_prev-b_ax_ineq 
		b_diff_y = b_ay_ineq_prev-b_ay_ineq

		dual_res_ax = self.rho_ineq*torch.mm(self.A_acc.T, b_diff_x.T).T 
		dual_res_ay = self.rho_ineq*torch.mm(self.A_acc.T, b_diff_y.T).T 
		

		return dual_res_ax, dual_res_ay 
	
	def compute_dual_res_lane(self, s_lane_prev, s_lane):

		b_diff_lane = s_lane-s_lane_prev 
		# b_diff_y = b_ay_ineq_prev-b_ay_ineq

		dual_res_lane = self.rho_lane*torch.mm(self.A_lane.T, b_diff_lane.T).T 
		
	
		return dual_res_lane 
	

	def safe_atan2(self, y, x):
	# Create a small epsilon to detect "close to zero"
		eps = 1e-9
		
		# Identify where BOTH inputs are essentially zero
		# (Using simple boolean logic or a norm check)
		is_zero = (torch.abs(y) < eps) & (torch.abs(x) < eps)
		
		# Replace (0,0) with (0,1) for the calculation. 
		# This prevents the denominator (x^2 + y^2) from being zero in the backward pass.
		# We use torch.where to keep the graph connected.
		x_safe = torch.where(is_zero, torch.ones_like(x), x)
		y_safe = torch.where(is_zero, torch.zeros_like(y), y)
		
		theta = torch.atan2(y_safe, x_safe)
		
		return theta

	def compute_alph_d(self, primal_sol, lamda_x, lamda_y, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs):
	 
		primal_sol_x = primal_sol[:, 0:self.nvar]
		primal_sol_y = primal_sol[:, self.nvar:2 * self.nvar]	

		x = torch.mm(self.P, primal_sol_x.T).T
		xdot = torch.mm(self.Pdot, primal_sol_x.T).T 
		xddot = torch.mm(self.Pddot, primal_sol_x.T).T
  
		y = torch.mm(self.P, primal_sol_y.T).T
		ydot = torch.mm(self.Pdot, primal_sol_y.T).T
		yddot = torch.mm(self.Pddot, primal_sol_y.T).T

		########################################################## Obstacle update
  
		x_extend = torch.tile(x, (1, self.num_obs*self.num_circles))
		y_extend = torch.tile(y, (1, self.num_obs*self.num_circles))

		wc_alpha = (x_extend - x_obs_circle_traj)
		ws_alpha = (y_extend - y_obs_circle_traj)

		wc_alpha = wc_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
		ws_alpha = ws_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
  
		alpha_obs = torch.atan2(ws_alpha * a_obs, wc_alpha * b_obs)
		c1_d = 1.0 * self.rho_obs*(a_obs**2 * torch.cos(alpha_obs)**2 + b_obs**2 * torch.sin(alpha_obs)**2)
		c2_d = 1.0 * self.rho_obs*(a_obs * wc_alpha * torch.cos(alpha_obs) + b_obs * ws_alpha * torch.sin(alpha_obs))
  
		d_temp = c2_d/c1_d
		d_obs = torch.maximum(torch.ones((self.num_batch, self.num * self.num_obs*self.num_circles), device=device), d_temp)
  

		
		###############################################33
		wc_alpha_vx = xdot
		ws_alpha_vy = ydot

		# alpha_v = torch.atan2( ws_alpha_vy, wc_alpha_vx)
		alpha_v = self.safe_atan2(ws_alpha_vy, wc_alpha_vx)

		wc_alpha_ax = xddot
		ws_alpha_ay = yddot
		# alpha_a = torch.atan2( ws_alpha_ay, wc_alpha_ax)
		alpha_a = self.safe_atan2(ws_alpha_ay, wc_alpha_ax)

		c1_d_v = 1.0 * self.rho_ineq * (torch.cos(alpha_v)**2 + torch.sin(alpha_v)**2)
		c2_d_v = 1.0 * self.rho_ineq * (wc_alpha_vx * torch.cos(alpha_v) + ws_alpha_vy * torch.sin(alpha_v))
		
		d_temp_v = c2_d_v/c1_d_v

		d_v = torch.clip(d_temp_v,  torch.tensor(self.v_min).to(device), torch.tensor(self.v_max).to(device))
	
	
	
		#####################################################################
		
		

		c1_d_a = 1.0 * self.rho_ineq * (torch.cos(alpha_a)**2 + torch.sin(alpha_a)**2)
		c2_d_a = 1.0 * self.rho_ineq * (wc_alpha_ax * torch.cos(alpha_a) + ws_alpha_ay * torch.sin(alpha_a))

		d_temp_a = c2_d_a/c1_d_a
		
		d_a = torch.clip(d_temp_a, torch.zeros((self.num_batch, self.num), device=device), torch.tensor(self.a_max).to(device) )
	
  
		############################### Lane 
  
		# Extending Dimension
		y_ub = y_ub[:, None]
		y_lb = y_lb[:, None]
  
		b_lane = torch.hstack(( y_ub * torch.ones((self.num_batch, self.num), device=device), -y_lb * torch.ones((self.num_batch, self.num), device=device)))

  
		s_lane = torch.maximum( torch.zeros((self.num_batch, 2 * self.num), device=device), -torch.mm(self.A_lane, primal_sol_y.T).T + b_lane)
		res_lane_vec = torch.mm(self.A_lane, primal_sol_y.T).T - b_lane + s_lane
		


		#########################################3

		res_ax_vec = xddot - d_a * torch.cos(alpha_a)
		res_ay_vec = yddot - d_a * torch.sin(alpha_a)
		
		res_vx_vec = xdot - d_v * torch.cos(alpha_v)
		res_vy_vec = ydot - d_v * torch.sin(alpha_v) 
  
		res_x_obs_vec = wc_alpha - a_obs * d_obs * torch.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - b_obs * d_obs * torch.sin(alpha_obs)
  
		# res_vel_vec = torch.hstack([res_vx_vec,  res_vy_vec])
		# res_acc_vec = torch.hstack([res_ax_vec,  res_ay_vec])
		# res_obs_vec = torch.hstack([res_x_obs_vec, res_y_obs_vec   ])
		
  
  
		# res_norm_batch = torch.linalg.norm(res_acc_vec, dim=1)**2 + \
		# 				 torch.linalg.norm(res_vel_vec, dim=1)**2 +torch.linalg.norm(res_lane_vec, axis = 1)**2+torch.linalg.norm(res_obs_vec, axis = 1)**2
		
		# res_norm_batch = torch.sqrt( torch.sum(res_acc_vec**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(res_vel_vec**2, dim = 1) +self.eps )\
		# 	             +torch.sqrt( torch.sum(res_lane_vec**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(res_obs_vec**2, dim = 1) +self.eps )
	   

		lamda_x = lamda_x - \
	  			  self.rho_ineq * torch.mm(self.A_acc.T, res_ax_vec.T).T - \
			   	  self.rho_ineq * torch.mm(self.A_vel.T, res_vx_vec.T).T-\
				  self.rho_obs*torch.mm(self.A_obs.T, res_x_obs_vec.T).T
				  
		lamda_y = lamda_y - \
	  			  self.rho_ineq * torch.mm(self.A_acc.T, res_ay_vec.T).T - \
			   	  self.rho_ineq * torch.mm(self.A_vel.T, res_vy_vec.T).T - \
				  self.rho_lane * torch.mm(self.A_lane.T, res_lane_vec.T).T-\
				  self.rho_obs*torch.mm(self.A_obs.T, res_y_obs_vec.T).T
	  
	   
		return alpha_a, d_a, lamda_x, lamda_y, alpha_v, d_v, alpha_obs, d_obs, s_lane
	

	def compute_b_prev(self, primal_sol_prev, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs):
	 
		primal_sol_x = primal_sol_prev[:, 0:self.nvar]
		primal_sol_y = primal_sol_prev[:, self.nvar:2 * self.nvar]	

		x = torch.mm(self.P, primal_sol_x.T).T
		xdot = torch.mm(self.Pdot, primal_sol_x.T).T 
		xddot = torch.mm(self.Pddot, primal_sol_x.T).T
  
		y = torch.mm(self.P, primal_sol_y.T).T
		ydot = torch.mm(self.Pdot, primal_sol_y.T).T
		yddot = torch.mm(self.Pddot, primal_sol_y.T).T

		########################################################## Obstacle update
  
		x_extend = torch.tile(x, (1, self.num_obs*self.num_circles))
		y_extend = torch.tile(y, (1, self.num_obs*self.num_circles))

		wc_alpha = (x_extend - x_obs_circle_traj)
		ws_alpha = (y_extend - y_obs_circle_traj)

		wc_alpha = wc_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
		ws_alpha = ws_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
  
		alpha_obs = torch.atan2(ws_alpha * a_obs, wc_alpha * b_obs)
		c1_d = 1.0 * self.rho_obs*(a_obs**2 * torch.cos(alpha_obs)**2 + b_obs**2 * torch.sin(alpha_obs)**2)
		c2_d = 1.0 * self.rho_obs*(a_obs * wc_alpha * torch.cos(alpha_obs) + b_obs * ws_alpha * torch.sin(alpha_obs))
  
		d_temp = c2_d/c1_d
		d_obs = torch.maximum(torch.ones((self.num_batch, self.num * self.num_obs*self.num_circles), device=device), d_temp)
  

		
		###############################################33
		wc_alpha_vx = xdot
		ws_alpha_vy = ydot
		# alpha_v = torch.atan2( ws_alpha_vy, wc_alpha_vx)
		alpha_v = self.safe_atan2(ws_alpha_vy, wc_alpha_vx)

		wc_alpha_ax = xddot
		ws_alpha_ay = yddot
		# alpha_a = torch.atan2( ws_alpha_ay, wc_alpha_ax)
		alpha_a = self.safe_atan2(ws_alpha_ay, wc_alpha_ax)

		c1_d_v = 1.0 * self.rho_ineq * (torch.cos(alpha_v)**2 + torch.sin(alpha_v)**2)
		c2_d_v = 1.0 * self.rho_ineq * (wc_alpha_vx * torch.cos(alpha_v) + ws_alpha_vy * torch.sin(alpha_v))
		
		d_temp_v = c2_d_v/c1_d_v

		d_v = torch.clip(d_temp_v,  torch.tensor(self.v_min).to(device), torch.tensor(self.v_max).to(device))
	
	
	
		#####################################################################
		
		

		c1_d_a = 1.0 * self.rho_ineq * (torch.cos(alpha_a)**2 + torch.sin(alpha_a)**2)
		c2_d_a = 1.0 * self.rho_ineq * (wc_alpha_ax * torch.cos(alpha_a) + ws_alpha_ay * torch.sin(alpha_a))

		d_temp_a = c2_d_a/c1_d_a
		
		d_a = torch.clip(d_temp_a, torch.zeros((self.num_batch, self.num), device=device), torch.tensor(self.a_max).to(device) )
	
  
		############################### Lane 
  
		# Extending Dimension
		y_ub = y_ub[:, None]
		y_lb = y_lb[:, None]
  
		b_lane = torch.hstack(( y_ub * torch.ones((self.num_batch, self.num), device=device), -y_lb * torch.ones((self.num_batch, self.num), device=device)))
		# print( (y_ub * torch.ones((self.num_batch, self.num), device=device)).size()  )
		# kk

  
		s_lane = torch.maximum( torch.zeros((self.num_batch, 2 * self.num), device=device), -torch.mm(self.A_lane, primal_sol_y.T).T + b_lane)
		
		

		b_ax_ineq = d_a * torch.cos(alpha_a)
		b_ay_ineq = d_a * torch.sin(alpha_a)

		b_vx_ineq = d_v * torch.cos(alpha_v)
		b_vy_ineq = d_v * torch.sin(alpha_v)
  
		temp_x_obs = d_obs * torch.cos(alpha_obs) * a_obs
		b_obs_x = x_obs_circle_traj + temp_x_obs
		 
		temp_y_obs = d_obs * torch.sin(alpha_obs) * b_obs
		b_obs_y = y_obs_circle_traj + temp_y_obs
		

		return b_ax_ineq, b_ay_ineq, b_vx_ineq, b_vy_ineq, b_obs_x, b_obs_y, s_lane
	

	def compute_dual_res(self, primal_sol, primal_sol_prev, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs):
	 
		primal_sol_x = primal_sol[:, 0:self.nvar]
		primal_sol_y = primal_sol[:, self.nvar:2 * self.nvar]	

		x = torch.mm(self.P, primal_sol_x.T).T
		xdot = torch.mm(self.Pdot, primal_sol_x.T).T 
		xddot = torch.mm(self.Pddot, primal_sol_x.T).T
  
		y = torch.mm(self.P, primal_sol_y.T).T
		ydot = torch.mm(self.Pdot, primal_sol_y.T).T
		yddot = torch.mm(self.Pddot, primal_sol_y.T).T

		########################################################## Obstacle update
  
		x_extend = torch.tile(x, (1, self.num_obs*self.num_circles))
		y_extend = torch.tile(y, (1, self.num_obs*self.num_circles))

		wc_alpha = (x_extend - x_obs_circle_traj)
		ws_alpha = (y_extend - y_obs_circle_traj)

		wc_alpha = wc_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
		ws_alpha = ws_alpha.reshape(self.num_batch, self.num * self.num_obs*self.num_circles)
  
		alpha_obs = torch.atan2(ws_alpha * a_obs, wc_alpha * b_obs)
		c1_d = 1.0 * self.rho_obs*(a_obs**2 * torch.cos(alpha_obs)**2 + b_obs**2 * torch.sin(alpha_obs)**2)
		c2_d = 1.0 * self.rho_obs*(a_obs * wc_alpha * torch.cos(alpha_obs) + b_obs * ws_alpha * torch.sin(alpha_obs))
  
		d_temp = c2_d/c1_d
		d_obs = torch.maximum(torch.ones((self.num_batch, self.num * self.num_obs*self.num_circles), device=device), d_temp)
  

		
		###############################################33
		wc_alpha_vx = xdot
		ws_alpha_vy = ydot

		# alpha_v = torch.atan2( ws_alpha_vy, wc_alpha_vx)
		# alpha_v = torch.atan2( ws_alpha_vy, wc_alpha_vx)
		alpha_v = self.safe_atan2(ws_alpha_vy, wc_alpha_vx)

		wc_alpha_ax = xddot
		ws_alpha_ay = yddot
		# alpha_a = torch.atan2( ws_alpha_ay, wc_alpha_ax)
		alpha_a = self.safe_atan2(ws_alpha_ay, wc_alpha_ax)

		c1_d_v = 1.0 * self.rho_ineq * (torch.cos(alpha_v)**2 + torch.sin(alpha_v)**2)
		c2_d_v = 1.0 * self.rho_ineq * (wc_alpha_vx * torch.cos(alpha_v) + ws_alpha_vy * torch.sin(alpha_v))
		
		d_temp_v = c2_d_v/c1_d_v

		d_v = torch.clip(d_temp_v,  torch.tensor(self.v_min).to(device), torch.tensor(self.v_max).to(device))
	
	
	
		#####################################################################
		
		

		c1_d_a = 1.0 * self.rho_ineq * (torch.cos(alpha_a)**2 + torch.sin(alpha_a)**2)
		c2_d_a = 1.0 * self.rho_ineq * (wc_alpha_ax * torch.cos(alpha_a) + ws_alpha_ay * torch.sin(alpha_a))

		d_temp_a = c2_d_a/c1_d_a
		
		d_a = torch.clip(d_temp_a, torch.zeros((self.num_batch, self.num), device=device), torch.tensor(self.a_max).to(device) )


		res_ax_vec = xddot - d_a * torch.cos(alpha_a)
		res_ay_vec = yddot - d_a * torch.sin(alpha_a)
		
		res_vx_vec = xdot - d_v * torch.cos(alpha_v)
		res_vy_vec = ydot - d_v * torch.sin(alpha_v) 
  
		res_x_obs_vec = wc_alpha - a_obs * d_obs * torch.cos(alpha_obs)
		res_y_obs_vec = ws_alpha - b_obs * d_obs * torch.sin(alpha_obs)
  
		res_vel_vec = torch.hstack([res_vx_vec,  res_vy_vec])
		res_acc_vec = torch.hstack([res_ax_vec,  res_ay_vec])
		res_obs_vec = torch.hstack([res_x_obs_vec, res_y_obs_vec   ])
		
  
	
  
		############################### Lane 
  
		# Extending Dimension
		y_ub_extend = y_ub[:, None]
		y_lb_extend = y_lb[:, None]
  
		b_lane = torch.hstack(( y_ub_extend * torch.ones((self.num_batch, self.num), device=device), -y_lb_extend * torch.ones((self.num_batch, self.num), device=device)))

		# print('test', (y_ub * torch.ones((self.num_batch, self.num), device=device)).size()  )
		# kk
		
		

		s_lane = torch.maximum( torch.zeros((self.num_batch, 2 * self.num), device=device), -torch.mm(self.A_lane, primal_sol_y.T).T + b_lane)
		res_lane_vec = torch.mm(self.A_lane, primal_sol_y.T).T - b_lane + s_lane
		

		b_ax_ineq = d_a * torch.cos(alpha_a)
		b_ay_ineq = d_a * torch.sin(alpha_a)

		b_vx_ineq = d_v * torch.cos(alpha_v)
		b_vy_ineq = d_v * torch.sin(alpha_v)
  
		temp_x_obs = d_obs * torch.cos(alpha_obs) * a_obs
		b_obs_x = x_obs_circle_traj + temp_x_obs
		 
		temp_y_obs = d_obs * torch.sin(alpha_obs) * b_obs
		b_obs_y = y_obs_circle_traj + temp_y_obs

		b_ax_ineq_prev, b_ay_ineq_prev, b_vx_ineq_prev, b_vy_ineq_prev, b_obs_x_prev, b_obs_y_prev, s_lane_prev = self.compute_b_prev(primal_sol_prev, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs)

		dual_res_obs_x, dual_res_obs_y = self.compute_dual_res_static_obs(b_obs_x_prev, b_obs_x, b_obs_y, b_obs_y_prev)
		dual_res_vx, dual_res_vy  = self.compute_dual_res_vel(b_vx_ineq_prev, b_vx_ineq, b_vy_ineq_prev, b_vy_ineq)
		dual_res_ax, dual_res_ay = self.compute_dual_res_acc(b_ax_ineq_prev, b_ax_ineq, b_ay_ineq_prev, b_ay_ineq)

		dual_res_obs = torch.hstack(( dual_res_obs_x, dual_res_obs_y   ))
		dual_res_vel = torch.hstack(( dual_res_vx, dual_res_vy  ))
		dual_res_acc = torch.hstack(( dual_res_ax, dual_res_ay  ))
		dual_res_lane = self.compute_dual_res_lane(s_lane_prev, s_lane)

		res_norm_batch = torch.sqrt( torch.sum(res_acc_vec**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(res_vel_vec**2, dim = 1) +self.eps )\
						 +torch.sqrt( torch.sum(res_obs_vec**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(res_lane_vec**2, dim = 1) +self.eps )
		
		dual_res_norm = torch.sqrt( torch.sum(dual_res_acc**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(dual_res_vel**2, dim = 1) +self.eps )\
						 +torch.sqrt( torch.sum(dual_res_obs**2, dim = 1) +self.eps )+torch.sqrt( torch.sum(dual_res_lane**2, dim = 1) +self.eps )
	   
		return dual_res_norm, res_norm_batch
	

	def compute_x(self, c_pred, b_eq_x, b_eq_y, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, alpha_obs, d_obs, alpha_a, d_a, alpha_v, d_v, y_ub, y_lb, s_lane):
		
		b_ax_ineq = d_a * torch.cos(alpha_a)
		b_ay_ineq = d_a * torch.sin(alpha_a)

		b_vx_ineq = d_v * torch.cos(alpha_v)
		b_vy_ineq = d_v * torch.sin(alpha_v)
  
		temp_x_obs = d_obs * torch.cos(alpha_obs) * a_obs
		b_obs_x = x_obs_circle_traj + temp_x_obs
		 
		temp_y_obs = d_obs * torch.sin(alpha_obs) * b_obs
		b_obs_y = y_obs_circle_traj + temp_y_obs
		
		# Extending Dimension
		y_ub = y_ub[:, None]
		y_lb = y_lb[:, None]
  	
		b_lane = torch.hstack([y_ub * torch.ones((self.num_batch, self.num), device=device), -y_lb * torch.ones((self.num_batch, self.num), device=device)])
		b_lane_aug = b_lane - s_lane

		c_x_pred = c_pred[:, 0 : self.nvar]
		c_y_pred = c_pred[:, self.nvar : 2*self.nvar]


		cost_x = self.rho_ineq * torch.mm(self.A_acc.T, self.A_acc) + \
				 self.rho_ineq * torch.mm(self.A_vel.T, self.A_vel) + \
				 +self.rho_projection*torch.mm(self.A_projection.T, self.A_projection)+\
				 self.rho_obs * torch.mm(self.A_obs.T, self.A_obs)+0.001*torch.eye(self.nvar, device = device)

				 
		cost_y = self.rho_ineq * torch.mm(self.A_acc.T, self.A_acc) + \
				 self.rho_ineq * torch.mm(self.A_vel.T, self.A_vel) + \
				 self.rho_lane * torch.mm(self.A_lane.T, self.A_lane)+self.rho_projection*torch.mm(self.A_projection.T, self.A_projection)+\
				 self.rho_obs * torch.mm(self.A_obs.T, self.A_obs)+0.001*torch.eye(self.nvar, device = device)
		
		cost_mat_x = torch.vstack([torch.hstack([cost_x, self.A_eq_x.T]), torch.hstack([self.A_eq_x, torch.zeros((self.A_eq_x.shape[0], self.A_eq_x.shape[0]), device=device)])])
		cost_mat_y = torch.vstack([torch.hstack([cost_y, self.A_eq_y.T]), torch.hstack([self.A_eq_y, torch.zeros((self.A_eq_y.shape[0], self.A_eq_y.shape[0]), device=device)])])


		lincost_x = -lamda_x  - \
		   		 	self.rho_ineq * torch.mm(self.A_acc.T, b_ax_ineq.T).T - \
				 	self.rho_ineq * torch.mm(self.A_vel.T, b_vx_ineq.T).T -\
					self.rho_projection*torch.mm(self.A_projection.T, c_x_pred.T).T-\
					self.rho_obs*torch.mm(self.A_obs.T, b_obs_x.T).T
			
			
		lincost_y = -lamda_y - \
		   		 	self.rho_ineq * torch.mm(self.A_acc.T, b_ay_ineq.T).T - \
					self.rho_ineq * torch.mm(self.A_vel.T, b_vy_ineq.T).T - \
					self.rho_lane * torch.mm(self.A_lane.T, b_lane_aug.T).T-\
					self.rho_projection*torch.mm(self.A_projection.T, c_y_pred.T).T-\
					self.rho_obs*torch.mm(self.A_obs.T, b_obs_y.T).T
				
		   
		sol_x = torch.linalg.solve(cost_mat_x, torch.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = torch.linalg.solve(cost_mat_y, torch.hstack(( -lincost_y, b_eq_y )).T).T

		primal_sol_x = sol_x[:,0:self.nvar]
		primal_sol_y = sol_y[:,0:self.nvar]

		primal_sol = torch.hstack([primal_sol_x, primal_sol_y])

		return primal_sol
	

	def compute_project_init(self, b_eq_x, b_eq_y, primal_sol):


		primal_sol_x = primal_sol[:, 0 : self.nvar]
		primal_sol_y = primal_sol[:, self.nvar : 2*self.nvar]


		cost_x = self.rho_projection*torch.mm(self.A_projection.T, self.A_projection)+0.001*torch.eye(self.nvar, device = device)
				 
		cost_y = self.rho_projection*torch.mm(self.A_projection.T, self.A_projection)+0.001*torch.eye(self.nvar, device = device)

		
		cost_mat_x = torch.vstack([torch.hstack([cost_x, self.A_eq_x.T]), torch.hstack([self.A_eq_x, torch.zeros((self.A_eq_x.shape[0], self.A_eq_x.shape[0]), device=device)])])
		cost_mat_y = torch.vstack([torch.hstack([cost_y, self.A_eq_y.T]), torch.hstack([self.A_eq_y, torch.zeros((self.A_eq_y.shape[0], self.A_eq_y.shape[0]), device=device)])])


		lincost_x = -self.rho_projection*torch.mm(self.A_projection.T, primal_sol_x.T).T
			
			
		lincost_y = -self.rho_projection*torch.mm(self.A_projection.T, primal_sol_y.T).T

			
		sol_x = torch.linalg.solve(cost_mat_x, torch.hstack(( -lincost_x, b_eq_x )).T).T
		sol_y = torch.linalg.solve(cost_mat_y, torch.hstack(( -lincost_y, b_eq_y )).T).T

		primal_sol_x = sol_x[:,0:self.nvar]
		primal_sol_y = sol_y[:,0:self.nvar]

		primal_sol = torch.hstack((primal_sol_x, primal_sol_y  ))

		return primal_sol
	
	def compute_spline_fit(self, x_pred_traj, y_pred_traj):



		cost_x = torch.mm(self.P.T, self.P)+0.001*torch.eye(self.nvar, device = device)
				 
		cost_y = torch.mm(self.P.T, self.P)+0.001*torch.eye(self.nvar, device = device)

		
		cost_mat_x = torch.vstack([torch.hstack([cost_x, self.A_eq_x.T]), torch.hstack([self.A_eq_x, torch.zeros((self.A_eq_x.shape[0], self.A_eq_x.shape[0]), device=device)])])
		cost_mat_y = torch.vstack([torch.hstack([cost_y, self.A_eq_y.T]), torch.hstack([self.A_eq_y, torch.zeros((self.A_eq_y.shape[0], self.A_eq_y.shape[0]), device=device)])])


		lincost_x = -torch.mm(self.P.T, x_pred_traj.T).T
			
			
		lincost_y = -torch.mm(self.P.T, y_pred_traj.T).T

			
		# sol_x = torch.linalg.solve(cost_mat_x, torch.hstack(( -lincost_x, b_eq_x )).T).T
		# sol_y = torch.linalg.solve(cost_mat_y, torch.hstack(( -lincost_y, b_eq_y )).T).T

		sol_x = torch.linalg.solve(cost_x, -lincost_x.T).T
		sol_y = torch.linalg.solve(cost_y, -lincost_y.T).T
		

		primal_sol_x = sol_x[:,0:self.nvar]
		primal_sol_y = sol_y[:,0:self.nvar]

		primal_sol = torch.hstack((primal_sol_x, primal_sol_y  ))

		return primal_sol



	

	def custom_forward(self, c_pred, init_state_ego, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, y_ub, y_lb, h):	
		
		# # Boundary conditions
		b_eq_x, b_eq_y = self.compute_boundary_layer_optim(init_state_ego)
	 
		
		accumulated_res_primal_list = []
		accumulated_res_fixed_point_list = []
		
		primal_sol = c_pred

		# primal_sol = torch.hstack(( c_x_pred, c_y_pred ))
		
		for i in range(0, self.maxiter):

			primal_sol_prev = primal_sol.clone()
			lamda_x_prev = lamda_x.clone()
			lamda_y_prev = lamda_y.clone()


			alpha_a, d_a, lamda_x, lamda_y, alpha_v, d_v, alpha_obs, d_obs, s_lane = self.compute_alph_d(primal_sol, lamda_x, lamda_y, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs)
			
			primal_sol = self.compute_x(c_pred, b_eq_x, b_eq_y, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, alpha_obs, d_obs, alpha_a, d_a, alpha_v, d_v, y_ub, y_lb, s_lane)


			dual_res_norm, res_norm_batch = self.compute_dual_res(primal_sol, primal_sol_prev, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs)

			sol_prev = torch.hstack(( primal_sol_prev, lamda_x_prev, lamda_y_prev  ))
			sol_current = torch.hstack(( primal_sol, lamda_x, lamda_y  ))

			r = torch.hstack(( sol_prev, sol_current, sol_current-sol_prev, dual_res_norm.reshape(self.num_batch, 1), res_norm_batch.reshape(self.num_batch, 1)  ))
			
			
			gru_output, h = self.gru_context(r, h)

			primal_delta = gru_output[:, 0: 2*self.nvar]
			lamda_delta = gru_output[:, 2*self.nvar:4*self.nvar]
			# primal_sol = primal_sol+primal_delta 
			# primal_sol = self.compute_project_init(b_eq_x, b_eq_y, primal_sol)
			# dual_res_norm, res_norm_batch = self.compute_dual_res(primal_sol, primal_sol_prev, x_obs_circle_traj, y_obs_circle_traj, y_ub, y_lb, a_obs, b_obs)


			lamda_x_delta = lamda_delta[:, 0: self.nvar]
			lamda_y_delta = lamda_delta[:, self.nvar: 2*self.nvar]
			lamda_x = lamda_x+lamda_x_delta 
			lamda_y = lamda_y+lamda_y_delta
			
			accumulated_res_primal_list.append(res_norm_batch)

	 
			

			# fixed_point_residual = (torch.linalg.norm(lamda_x-lamda_x_prev, dim = 1)**2+torch.linalg.norm(lamda_y-lamda_y_prev, dim = 1)**2+
			#                          torch.linalg.norm(alpha_v_prev-alpha_v, dim = 1)**2+torch.linalg.norm(d_v_prev-d_v, dim = 1)**2+\
			# 						 torch.linalg.norm(alpha_obs_prev-alpha_obs, dim = 1)**2+torch.linalg.norm(d_obs_prev-d_obs, dim = 1)**2+\
			# 						  torch.linalg.norm(alpha_a_prev-alpha_a, dim = 1)**2+torch.linalg.norm(d_a_prev-d_a, dim = 1)**2+torch.linalg.norm(s_lane_prev-s_lane, dim = 1)**2)

			
			# fixed_point_residual = (torch.sqrt(torch.sum( (lamda_x-lamda_x_prev)**2, dim = 1)+self.eps)+torch.sqrt( torch.sum((lamda_y-lamda_y_prev)**2, dim = 1))+
			#                          torch.sqrt( torch.sum( (alpha_v_prev-alpha_v)**2, dim = 1)+self.eps)+torch.sqrt(  torch.sum( (d_v_prev-d_v)**2, dim = 1)+self.eps)+\
			# 						 torch.sqrt( torch.sum( (alpha_obs_prev-alpha_obs)**2, dim = 1)+self.eps)+torch.sqrt( torch.sum( (d_obs_prev-d_obs)**2, dim = 1)+self.eps)+\
			# 						  torch.sqrt( torch.sum( (alpha_a_prev-alpha_a)**2, dim = 1)+self.eps)+torch.sqrt(  torch.sum( (d_a_prev-d_a)**2, dim = 1)+self.eps)+torch.sqrt( torch.sum( (s_lane_prev-s_lane)**2, dim = 1)+self.eps))

			
			fixed_point_residual = dual_res_norm
			
			accumulated_res_fixed_point_list.append(fixed_point_residual)

		
		res_primal_stack = torch.stack(accumulated_res_primal_list )
		res_fixed_point_stack = torch.stack(accumulated_res_fixed_point_list )
  
		accumulated_res_primal = torch.sum(res_primal_stack, dim = 0)/(self.maxiter)
		accumulated_res_fixed_point = torch.sum(res_fixed_point_stack, dim = 0)/self.maxiter

	
		return 	primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	

	def decoder_function(self, obs_data_scaled, init_state_ego, y_ub, y_lb, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, x_pred_traj, y_pred_traj):
		

		traj_input = torch.hstack(( x_pred_traj, y_pred_traj  ))
		# print(traj_input.size())

		traj_input = traj_input.reshape(self.num_batch, 2, self.num)
		traj_emb = self.cnn_emb(traj_input)
		state_emb = self.mlp_state(init_state_ego)
		obs_emb = self.point_net(obs_data_scaled)

		emb_aug = torch.hstack(( state_emb, traj_emb, obs_emb   ))

		neural_output_batch = self.mlp_pred(emb_aug)

		c_pred_delta = neural_output_batch[:, 0: 2*self.nvar]
		lamda = neural_output_batch[:, 2*self.nvar:4*self.nvar]
		lamda_x = lamda[:, 0:self.nvar]
		lamda_y = lamda[:, self.nvar:2*self.nvar]

		c_pred = self.compute_spline_fit(x_pred_traj, y_pred_traj)
		c_pred = c_pred+c_pred_delta

		h = self.gru_init(emb_aug)

	
		primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack =  self.custom_forward(c_pred, init_state_ego, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, lamda_x, lamda_y, y_ub, y_lb, h)

		return primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	
	def ss_loss(self, accumulated_res_primal, accumulated_res_fixed_point, primal_sol, x_pred_traj, y_pred_traj):

		primal_loss = (0.5 * (torch.mean(accumulated_res_primal)))
		fixed_point_loss = (0.5 * (torch.mean(accumulated_res_fixed_point)))
  
		primal_sol_x = primal_sol[:, 0:self.nvar]
		primal_sol_y = primal_sol[:, self.nvar:2 * self.nvar]	
		
		x = torch.mm(self.P, primal_sol_x.T).T 
		y = torch.mm(self.P, primal_sol_y.T).T 
		
	
		traj_loss = 0.5*self.rcl_loss(x, x_pred_traj)+0.5*self.rcl_loss(y, y_pred_traj)

		# smoothness = 0.5*torch.mean(torch.linalg.norm(primal_sol, dim = 1))
		obj_value = traj_loss
	
		loss = primal_loss+fixed_point_loss+0.2*obj_value
 
		return loss, fixed_point_loss, primal_loss, obj_value
	
	def forward(self, init_state_ego, y_ub, y_lb, obs_data_min, obs_data_max, x_obs, y_obs, vx_obs, vy_obs, psi_obs, dim_x_obs, dim_y_obs, obs_data, x_pred_traj, y_pred_traj):

		
		obs_data_scaled = (obs_data - obs_data_min) / (obs_data_max - obs_data_min)

		x_obs_circle_traj, y_obs_circle_traj, psi_obs_circle_traj = self.compute_obs_trajectories_batch(x_obs, y_obs, psi_obs, dim_x_obs, dim_y_obs, vx_obs, vy_obs)
		a_obs, b_obs = self.compute_obs_ellipse_batch(dim_x_obs, dim_y_obs)
  
		# Decode y
		primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack = self.decoder_function(obs_data_scaled, init_state_ego, y_ub, y_lb, x_obs_circle_traj, y_obs_circle_traj, a_obs, b_obs, x_pred_traj, y_pred_traj)
		
		# predict_traj = (P_diag @ primal_sol.T).T
		# predict_acc = (Pddot_diag @ primal_sol.T).T

		return 	primal_sol, accumulated_res_primal, accumulated_res_fixed_point, res_primal_stack, res_fixed_point_stack
	

	
	

	
	

	

	
	

	




	
	
	
	
	
		