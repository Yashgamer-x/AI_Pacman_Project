# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        score = successorGameState.getScore()
        foodPositions = newFood.asList()

        # Encouraging Pacman to collect food
        if foodPositions:
            foodDistances = [
                util.manhattanDistance(newPos, food)
                for food in foodPositions
            ]
            nearestFoodDistance = min(foodDistances)
            score += 10.0 / (nearestFoodDistance + 1)
            score -= 4.0 * len(foodPositions)

        # Avoid Dangerous ghosts and chase scared ghosts
        for ghost, scaredTime in zip(newGhostStates, newScaredTimes):
            ghostPosition = ghost.getPosition()
            ghostDistance = util.manhattanDistance(newPos, ghostPosition)

            if scaredTime > 0:
                score += 15.0/(ghostDistance + 1)
            else:
                if ghostDistance == 0:
                    return float("-inf")
                elif ghostDistance <= 1:
                    score -= 1000
                elif ghostDistance <= 2:
                    score -= 200
                elif ghostDistance <= 3:
                    score -= 50

        # Avoids the unnecessary stopping
        if action == Directions.STOP:
            score -= 10

        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        self.numAgents = gameState.getNumAgents()

        legalActions = gameState.getLegalActions(0)

        if not legalActions:
            return Directions.STOP

        bestAction = legalActions[0]
        bestValue = float("-inf")

        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)

            if self.numAgents > 1:
                value = self.minimax(successor, 1, 0)
            else:
                value = self.minimax(successor, 0, 1)

            if value > bestValue:
                bestValue = value
                bestAction = action

        return bestAction

    def minimax(self, state: GameState, agentIndex: int, depth: int):
        """
        Decide whether the current agent should maximize or minimize.
        """

        if self.isTerminal(state, depth):
            return self.evaluationFunction(state)

        if agentIndex == 0:
            return self.maxValue(state, agentIndex, depth)

        return self.minValue(state, agentIndex, depth)

    def maxValue(self, state: GameState, agentIndex: int, depth: int):
        """
        Pacman chooses the action with the highest value.
        """

        legalActions = state.getLegalActions(agentIndex)

        if not legalActions:
            return self.evaluationFunction(state)

        bestValue = float("-inf")

        for action in legalActions:
            successor = state.generateSuccessor(agentIndex, action)

            if self.numAgents > 1:
                nextAgent = 1
                nextDepth = depth
            else:
                nextAgent = 0
                nextDepth = depth + 1

            value = self.minimax(successor, nextAgent, nextDepth)

            bestValue = max(bestValue, value)

        return bestValue

    def minValue(self, state: GameState, agentIndex: int, depth: int):
        """
        Each ghost chooses the action with the lowest value for Pacman.
        """

        legalActions = state.getLegalActions(agentIndex)

        if not legalActions:
            return self.evaluationFunction(state)

        bestValue = float("inf")

        for action in legalActions:
            successor = state.generateSuccessor(agentIndex, action)

            if agentIndex == self.numAgents - 1:
                # The last ghost finishes the current ply.
                nextAgent = 0
                nextDepth = depth + 1
            else:
                # Move to the next ghost in the same ply.
                nextAgent = agentIndex + 1
                nextDepth = depth

            value = self.minimax(successor, nextAgent, nextDepth)

            bestValue = min(bestValue, value)

        return bestValue

    def isTerminal(self, state: GameState, depth: int):
        """
        Check whether the search should stop.
        """

        return (
                state.isWin()
                or state.isLose()
                or depth == self.depth
        )


class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        self.numAgents = gameState.getNumAgents()
        alpha = float("-inf")
        beta = float("inf")
        bestAction = Directions.STOP
        bestValue = float("-inf")
        legalActions = gameState.getLegalActions(0)

        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)

            if self.numAgents > 1:
                value = self.minValue(successor, 1, 0, alpha, beta)
            else:
                value = self.maxValue(successor, 0, 1, alpha, beta)

            if value > bestValue:
                bestValue = value
                bestAction = action

            alpha = max(alpha, value)

        return bestAction

    def maxValue(self, state, agentIndex, depth, alpha, beta):
        """
        Pacman's turn: maximize the evaluation value.
        """

        if self.isTerminal(state, depth):
            return self.evaluationFunction(state)

        legalActions = state.getLegalActions(agentIndex)

        if not legalActions:
            return self.evaluationFunction(state)

        value = float("-inf")

        for action in legalActions:
            successor = state.generateSuccessor(agentIndex, action)

            if self.numAgents > 1:
                nextValue = self.minValue(
                    successor, 1, depth, alpha, beta
                )
            else:
                nextValue = self.maxValue(
                    successor, 0, depth + 1, alpha, beta
                )

            value = max(value, nextValue)

            # Prune only when value is strictly greater than beta.
            if value > beta:
                return value

            alpha = max(alpha, value)

        return value

    def minValue(self, gameState: GameState, agentIndex: int, depth: int, alpha, beta):
        """
        Ghosts' turn: minimize Pacman's evaluation value.
        """
        if self.isTerminal(gameState, depth):
            return self.evaluationFunction(gameState)

        legalActions = gameState.getLegalActions(agentIndex)

        if not legalActions:
            return self.evaluationFunction(gameState)

        value = float("inf")

        for action in legalActions:
            successor = gameState.generateSuccessor(agentIndex, action)

            if agentIndex == self.numAgents - 1:
                nextValue = self.maxValue(
                    successor, 0, depth + 1, alpha, beta
                )
            else:
                # Move to the next ghost without increasing depth.
                nextValue = self.minValue(
                    successor, agentIndex + 1, depth, alpha, beta
                )

            value = min(value, nextValue)

            if value < alpha:
                return value

            beta = min(beta, value)
        return value

    def isTerminal(self, state: GameState, depth:int)->bool:
        """
        Determine whether the search should stop.
        """
        return (
                state.isWin()
                or state.isLose()
                or depth == self.depth
        )

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        self.numAgents = gameState.getNumAgents()

        bestAction = Directions.STOP
        bestValue = float("-inf")

        legalActions = gameState.getLegalActions(0)

        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)

            if self.numAgents > 1:
                value = self.expectValue(successor, 1, 0)
            else:
                value = self.maxValue(successor, 0, 1)

            if value > bestValue:
                bestValue = value
                bestAction = action
        return bestAction

    def expectValue(self, gameState: GameState, agentIndex:int, depth: int)->float:
        if self.isTerminal(gameState, depth):
            return self.evaluationFunction(gameState)

        legalActions = gameState.getLegalActions(agentIndex)

        if not legalActions:
            return self.evaluationFunction(gameState)

        totalValue = 0

        for action in legalActions:
            successor = gameState.generateSuccessor(agentIndex, action)

            if agentIndex == self.numAgents - 1:
                value = self.maxValue(successor, 0, depth+1)
            else:
                value = self.expectValue(successor, agentIndex+1, depth)

            totalValue += value

        return totalValue / len(legalActions)

    def maxValue(self, gameState: GameState, agentIndex: int, depth: int):
        if self.isTerminal(gameState, depth):
            return self.evaluationFunction(gameState)

        legalActions = gameState.getLegalActions(agentIndex)

        if not legalActions:
            return self.evaluationFunction(gameState)

        bestValue = float("-inf")

        for action in legalActions:
            successor = gameState.generateSuccessor(agentIndex, action)

            if self.numAgents > 1:
                value = self.expectValue(successor, 1, depth)
            else:
                value = self.maxValue(successor, 0, depth + 1)

            bestValue = max(bestValue, value)

        return bestValue

    def isTerminal(self, gameState: GameState, depth: int):
        return (
            gameState.isWin()
            or gameState.isLose()
            or depth == self.depth
        )


def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    "*** YOUR CODE HERE ***"
    if currentGameState.isWin():
        return float("inf")

    if currentGameState.isLose():
        return float("-inf")

    from util import manhattanDistance

    pacmanPosition = currentGameState.getPacmanPosition()
    food = currentGameState.getFood().asList()
    capsules = currentGameState.getCapsules()
    ghosts = currentGameState.getGhostStates()

    score = currentGameState.getScore()

    # Encourage Pacman to collect remaining food.
    if food:
        foodDistances = [
            manhattanDistance(pacmanPosition, foodPosition)
            for foodPosition in food
        ]

        nearestFoodDistance = min(foodDistances)

        score += 10.0 / (nearestFoodDistance + 1)
        score -= 4.0 * len(food)

    # Encourage Pacman to collect power capsules.
    score -= 15.0 * len(capsules)

    if capsules:
        capsuleDistances = [
            manhattanDistance(pacmanPosition, capsulePosition)
            for capsulePosition in capsules
        ]
        score += 5.0 / (min(capsuleDistances) + 1)

    # Avoid active ghosts, but approach frightened ghosts.
    for ghost in ghosts:
        ghostPosition = ghost.getPosition()
        ghostDistance = manhattanDistance(
            pacmanPosition, ghostPosition
        )

        if ghost.scaredTimer > 0:
            score += 20.0 / (ghostDistance + 1)
        else:
            if ghostDistance <= 1:
                score -= 300
            elif ghostDistance <= 2:
                score -= 120.0 / ghostDistance
            else:
                score -= 3.0 / ghostDistance

    return score

# Abbreviation
better = betterEvaluationFunction
