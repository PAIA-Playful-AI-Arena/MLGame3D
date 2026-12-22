"""
Game Runner Module

This module provides a class for running games with MLPlay instances in Unity environments asynchronously.
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError

from mlgame3d.game_env import GameEnvironment
from mlgame3d.mlplay import get_default_action
from mlgame3d.recorder import ErrorEnum, recorder

class GameRunner:
    """
    A class for running games with MLPlay instances in Unity environments asynchronously.
    
    This class supports asynchronous MLPlay execution, which prevents slow MLPlay instances 
    from blocking the game loop.
    """
    
    def __init__(
        self,
        env: GameEnvironment,
        mlplays: List[Any],
        max_episodes: int = 10,
        render: bool = True,
        mlplay_timeout: float = 0.1,  # Default timeout for MLPlay actions
        game_parameters: Dict[str, Any] = None,  # Game parameters to pass to MLPlay instances
        mlplay_to_behavior_map: Dict[int, str] = None  # Mapping from MLPlay index to behavior name
    ):
        """
        Initialize the game runner.
        
        Args:
            env: The game environment
            mlplays: A list of MLPlay instances to use (up to 4)
            max_episodes: The maximum number of episodes to run
            max_steps_per_episode: The maximum number of steps per episode
            render: Whether to render the game
            mlplay_timeout: Timeout in seconds for MLPlay actions
        """
        self.env = env
        self.mlplays = mlplays
        self.max_episodes = max_episodes
        self.render = render
        self.mlplay_timeout = mlplay_timeout
        if len(mlplays) > 0:
            self.executor = ThreadPoolExecutor(max_workers=len(mlplays))
        self.game_parameters = game_parameters or {}
        self.mlplay_to_behavior_map = mlplay_to_behavior_map or {}
        
        # If no mapping is provided, create a default mapping
        if not self.mlplay_to_behavior_map and len(mlplays) > 0:
            for i in range(len(mlplays)):
                if i < len(env.behavior_names):
                    self.mlplay_to_behavior_map[i] = env.behavior_names[i]
        
        # Pass game parameters to MLPlay instances if they have parameters in __init__
        for mlplay in mlplays:
            if hasattr(mlplay, 'parameters'):
                mlplay.parameters.update(self.game_parameters)
        
        # Statistics
        self.mlplay_names = [getattr(mlplay, 'name', f"MLPlay{i+1}") for i, mlplay in enumerate(mlplays)]
    
    def run(self) -> None:
        """
        Run the game for the specified number of episodes.
        
        Returns:
            A dictionary of statistics about the run
        """
        try:
            for episode in range(self.max_episodes):
                # Let the recorder know where we are so warnings/errors carry the right position
                recorder.episode = episode + 1
                recorder.step = 0

                # Reset the environment and MLPlay instances
                observations = self.env.reset()

                episode_step = 0
                done = False
                info = {}

                print(f"Starting episode {episode+1}/{self.max_episodes}")

                # Run the episode
                while not done:
                    recorder.step = episode_step

                    # Get actions from all MLPlay instances asynchronously
                    actions = self._update_mlplays_async(observations, done, info)

                    # Take a step in the environment
                    next_observations, rewards, done, info = self.env.step(actions)

                    # Update for the next step
                    observations = next_observations

                    episode_step += 1

                print(f"Episode {episode+1} finished: steps={episode_step}")

                # Show every MLPlay how the episode ended before resetting it. The loop
                # above only calls update() while the episode is running, so without
                # this the terminal observations and done=True would never reach it.
                recorder.step = episode_step
                self._notify_mlplays_done(observations, info)

                for mlplay in self.mlplays:
                    if hasattr(mlplay, 'reset') and callable(getattr(mlplay, 'reset')):
                        try:
                            mlplay.reset()
                        except Exception as e:
                            recorder.exception(ErrorEnum.AI_EXEC_ERROR, f"Error resetting MLPlay instance {mlplay.name}: {e}")

                # Write this episode's warnings/errors to the record folder
                recorder.flush()
        finally:
            # Make sure anything buffered is written even if the run is interrupted mid-episode
            recorder.flush()

        return
    
    def _submit_updates(self,
                        observations: Dict[str, Dict[str, np.ndarray]],
                        done: bool,
                        info: Dict[str, Any],
                        skip_empty: bool = False) -> List[Tuple[Future, int]]:
        """
        Call update() on every MLPlay instance in the thread pool.

        Args:
            observations: Observations of each behavior, keyed by behavior name
            done: Whether the episode is done
            info: Additional information
            skip_empty: Skip the MLPlay instances whose behavior has no observation

        Returns:
            A list of (future, MLPlay index) pairs, one for each update() call made
        """
        # Create a future for each MLPlay instance
        futures = []
        for i, mlplay in enumerate(self.mlplays):
            if hasattr(mlplay, 'update') and callable(getattr(mlplay, 'update')):
                # Get the behavior name for this MLPlay instance
                behavior_name = self.mlplay_to_behavior_map.get(i)
                
                if behavior_name is None:
                    recorder.warning(f"No behavior name mapped for MLPlay instance {i}. Skipping.")
                    continue

                if behavior_name not in observations:
                    recorder.warning(f"Behavior name {behavior_name} not found in observations. Skipping.")
                    continue

                if skip_empty and not observations[behavior_name]:
                    continue

                # Get keyboard state if available
                keyboard = set()
                if hasattr(self.env, 'keyboard_state_channel'):
                    keyboard = self.env.keyboard_state_channel.get_pressed_keys()
                
                # Check if MLPlay's update method accepts keyboard parameter
                if hasattr(mlplay, 'update'):
                    update_method = getattr(mlplay, 'update')
                    import inspect
                    params = inspect.signature(update_method).parameters
                    
                    if 'keyboard' in params:
                        # MLPlay's update method accepts keyboard parameter
                        future = self.executor.submit(
                            mlplay.update,
                            observations[behavior_name],
                            done,
                            info,
                            keyboard
                        )
                    else:
                        # MLPlay's update method doesn't accept keyboard parameter
                        future = self.executor.submit(
                            mlplay.update,
                            observations[behavior_name],
                            done,
                            info
                        )
                else:
                    continue
                futures.append((future, i))
            else:
                recorder.warning(f"MLPlay instance {i+1} does not have an update method.")

        return futures

    def _update_mlplays_async(self,
                            observations: List[Dict[str, np.ndarray]],
                            done: bool,
                            info: Dict[str, Any]) -> List[np.ndarray]:
        """
        Update all MLPlay instances asynchronously and get their actions.

        Args:
            observations: A list of observations for each MLPlay instance
            rewards: A list of rewards for each MLPlay instance
            done: Whether the episode is done
            info: Additional information

        Returns:
            A list of actions from each MLPlay instance
        """
        futures = self._submit_updates(observations, done, info)

        # Wait for all futures to complete with timeout
        actions = {}  # Initialize with None
        for future, i in futures:
            # Get the behavior name for this MLPlay instance
            behavior_name = self.mlplay_to_behavior_map.get(i)
            if behavior_name is None:
                continue
                
            try:
                # Wait for the MLPlay instance to update with timeout
                action = future.result(timeout=self.mlplay_timeout)
                # Use a default action if the MLPlay instance returns None
                if action is None:
                    recorder.warning(f"MLPlay {self.mlplay_names[i]} returned None. Using default action.")
                    action = get_default_action(self.env.get_action_space_info(behavior_name))
                actions[behavior_name] = [action]
            except TimeoutError:
                recorder.warning(f"MLPlay {self.mlplay_names[i]} timed out after {self.mlplay_timeout:.3f}s. Using default action.")
                # Cancel the future to prevent it from continuing to run in the background
                future.cancel()
                # Use a default action if the MLPlay instance times out
                actions[behavior_name] = [get_default_action(self.env.get_action_space_info(behavior_name))]
            except Exception as e:
                recorder.exception(ErrorEnum.AI_EXEC_ERROR, f"Error updating MLPlay {self.mlplay_names[i]}: {e}")
                # Use a default action if the MLPlay instance fails
                actions[behavior_name] = [get_default_action(self.env.get_action_space_info(behavior_name))]

        return actions

    def _notify_mlplays_done(self,
                             observations: Dict[str, Dict[str, np.ndarray]],
                             info: Dict[str, Any]) -> None:
        """
        Call update() one last time with the terminal observations and done=True.

        The episode is over, so the actions returned by this call are discarded. It is
        what lets an MLPlay instance see the outcome of its last action (for example to
        compute the final reward) before reset() is called.

        Args:
            observations: The terminal observations of each behavior, keyed by behavior name
            info: Additional information about the terminal step
        """
        for future, i in self._submit_updates(observations, True, info, skip_empty=True):
            try:
                future.result(timeout=self.mlplay_timeout)
            except TimeoutError:
                recorder.warning(f"MLPlay {self.mlplay_names[i]} timed out after {self.mlplay_timeout:.3f}s on the final update of the episode.")
                # Cancel the future to prevent it from continuing to run in the background
                future.cancel()
            except Exception as e:
                recorder.exception(ErrorEnum.AI_EXEC_ERROR, f"Error updating MLPlay {self.mlplay_names[i]} at the end of the episode: {e}")
