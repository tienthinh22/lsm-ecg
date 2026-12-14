"""Which internal synapses to remove so that a liquid has no loop (3.7).

A loop is a chain of synapses that leads from a neuron back to itself: activity that goes around one keeps coming
back after the input has moved on (the liquid's echo). A network without loops is feed-forward: activity passes
through once and leaves. Removing the fewest synapses that leaves no loop is the minimum feedback arc set problem.
It is NP-hard in general, but small enough here to solve exactly with an integer program:

* The run's liquids (Maass's network of each seed, and the liquid of [1] of each seed with the 200 channels of
  its multi-threshold picks) have their exact minimum stored in loop_removals.json, made once by
  src/make_loop_removals.py. They are stored, not solved during the run, because a solver may return any one of
  several equally small sets, depending on its version, and every machine must build the same control. A stored
  set is used only for the synapses it was made from (their fingerprint), after checking that it leaves no loop.
* Any other liquid (tests, other encodings) gets a deterministic heuristic:
  1. A synapse onto itself is always removed. A synapse between two different loop groups (strongly connected
     components) is on no loop, so it is kept.
  2. Inside each loop group, the neurons are put in an order with few synapses pointing backwards: the greedy order
     of Eades, Lin and Smyth (1993), then single-neuron moves, each neuron to the place in the order with the
     fewest backward synapses, while any move removes one. Removing every backward synapse leaves no loop.
  3. A removed synapse that can be put back without closing a loop is put back.
"""
import hashlib
import json
import os

import numpy
import scipy.optimize
import scipy.sparse
import scipy.sparse.csgraph

STORED_REMOVALS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "loop_removals.json")


def loopGroups(neuronCount, presynapticNeurons, postsynapticNeurons):
    """The loop group (strongly connected component) of each neuron: two neurons are in the same group when each
    can reach the other through synapses."""
    graph = scipy.sparse.csr_matrix(
        (numpy.ones(len(presynapticNeurons)), (presynapticNeurons, postsynapticNeurons)),
        shape = (neuronCount, neuronCount)
    )
    return scipy.sparse.csgraph.connected_components(graph, directed = True, connection = "strong")[1]


def greedyOrder(nodeCount, sources, targets):
    """Eades, Lin and Smyth's order of the nodes 0..nodeCount-1 for the edges sources -> targets: sinks go to the
    end, sources to the front, and otherwise the node with the largest out-degree minus in-degree to the front.
    Ties go to the lowest node."""
    outNeighbours = [[] for _ in range(nodeCount)]
    inNeighbours = [[] for _ in range(nodeCount)]
    for source, target in zip(sources.tolist(), targets.tolist()):
        outNeighbours[source].append(target)
        inNeighbours[target].append(source)
    outDegree = numpy.array([len(neighbours) for neighbours in outNeighbours])
    inDegree = numpy.array([len(neighbours) for neighbours in inNeighbours])
    remaining = numpy.ones(nodeCount, bool)
    front, back = [], []

    def take(node):
        """Place a node: it leaves the remaining graph, and its neighbours' degrees drop."""
        remaining[node] = False
        for target in outNeighbours[node]:
            inDegree[target] -= 1
        for source in inNeighbours[node]:
            outDegree[source] -= 1

    while remaining.any():
        # Sinks to the back and sources to the front, as long as any appear
        changed = True
        while changed:
            changed = False
            for node in numpy.flatnonzero(remaining & (outDegree == 0)).tolist():
                if remaining[node] and outDegree[node] == 0:
                    take(node)
                    back.append(node)
                    changed = True
            for node in numpy.flatnonzero(remaining & (inDegree == 0)).tolist():
                if remaining[node] and inDegree[node] == 0:
                    take(node)
                    front.append(node)
                    changed = True

        # Then the node with the largest out-degree minus in-degree to the front
        if remaining.any():
            candidates = numpy.flatnonzero(remaining)
            node = int(candidates[numpy.argmax((outDegree - inDegree)[candidates])])
            take(node)
            front.append(node)
    return numpy.array(front + back[::-1], numpy.int64)


def improvedOrder(order, sources, targets):
    """Moves one node at a time to the place in the order with the fewest backward edges at that node, while any
    move removes a backward edge. Each node is tried in turn, lowest first; a tie keeps the node where it is."""
    nodeCount = len(order)
    order = list(order)
    inNeighbours = [sources[targets == node] for node in range(nodeCount)]
    outNeighbours = [targets[sources == node] for node in range(nodeCount)]
    improved = True
    while improved:
        improved = False
        for node in range(nodeCount):
            others = [other for other in order if other != node]
            rankOfOther = numpy.empty(nodeCount, numpy.int64)
            rankOfOther[others] = numpy.arange(nodeCount - 1)
            # Inserting the node at slot k (before others[k]; k = nodeCount - 1 is the end): its incoming edges
            # from others at rank >= k and its outgoing edges to others at rank < k point backwards.
            incomingAt = numpy.bincount(rankOfOther[inNeighbours[node]], minlength = nodeCount)
            outgoingAt = numpy.bincount(rankOfOther[outNeighbours[node]], minlength = nodeCount)
            backwardAtSlot = (
                incomingAt[::-1].cumsum()[::-1]
                + numpy.concatenate(([0], outgoingAt.cumsum()[:-1]))
            )
            currentSlot = order.index(node)
            bestSlot = int(numpy.argmin(backwardAtSlot))
            if backwardAtSlot[bestSlot] < backwardAtSlot[currentSlot]:
                order = others[:bestSlot] + [node] + others[bestSlot:]
                improved = True
    return numpy.array(order, numpy.int64)


def reaches(start, goal, outNeighbours):
    """Whether goal can be reached from start through the edges of outNeighbours (sets)."""
    seen, frontier = {start}, [start]
    while frontier:
        node = frontier.pop()
        if node == goal:
            return True
        for neighbour in outNeighbours[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                frontier.append(neighbour)
    return False


def isLoopFree(neuronCount, presynapticNeurons, postsynapticNeurons):
    """Whether the synapses have no loop: every neuron can be taken away once nothing leads into it."""
    inDegree = numpy.bincount(postsynapticNeurons, minlength = neuronCount)
    outNeighbours = [[] for _ in range(neuronCount)]
    for source, target in zip(presynapticNeurons.tolist(), postsynapticNeurons.tolist()):
        outNeighbours[source].append(target)
    frontier, taken = numpy.flatnonzero(inDegree == 0).tolist(), 0
    while frontier:
        node = frontier.pop()
        taken += 1
        for target in outNeighbours[node]:
            inDegree[target] -= 1
            if inDegree[target] == 0:
                frontier.append(target)
    return taken == neuronCount


def heuristicLoopFreeSynapses(neuronCount, presynapticNeurons, postsynapticNeurons):
    """A mask over the synapses: True for the ones kept. The kept synapses have no loop; the heuristic of this
    file's description (steps 1-3) chooses which to remove."""
    presynapticNeurons = numpy.asarray(presynapticNeurons, numpy.int64)
    postsynapticNeurons = numpy.asarray(postsynapticNeurons, numpy.int64)
    # Step 1: self-synapses removed; only synapses inside a loop group can be on a loop
    keep = presynapticNeurons != postsynapticNeurons
    group = loopGroups(neuronCount, presynapticNeurons[keep], postsynapticNeurons[keep])
    insideGroup = keep & (group[presynapticNeurons] == group[postsynapticNeurons])

    # Step 2: inside each loop group, order the neurons and remove the synapses that point backwards
    for groupLabel in numpy.unique(group[presynapticNeurons[insideGroup]]):
        nodes = numpy.flatnonzero(group == groupLabel)                         # ascending neuron index
        local = numpy.full(neuronCount, -1, numpy.int64)
        local[nodes] = numpy.arange(len(nodes))
        synapses = numpy.flatnonzero(insideGroup & (group[presynapticNeurons] == groupLabel))
        sources, targets = local[presynapticNeurons[synapses]], local[postsynapticNeurons[synapses]]
        order = improvedOrder(greedyOrder(len(nodes), sources, targets), sources, targets)
        position = numpy.empty(len(nodes), numpy.int64)
        position[order] = numpy.arange(len(nodes))
        keep[synapses[position[sources] > position[targets]]] = False

    # Step 3: put back every removed synapse that closes no loop, in (pre, post) order
    outNeighbours = [set() for _ in range(neuronCount)]
    for synapse in numpy.flatnonzero(keep).tolist():
        outNeighbours[int(presynapticNeurons[synapse])].add(int(postsynapticNeurons[synapse]))
    removed = numpy.flatnonzero(~keep & (presynapticNeurons != postsynapticNeurons))
    for synapse in removed[numpy.lexsort((postsynapticNeurons[removed], presynapticNeurons[removed]))].tolist():
        source, target = int(presynapticNeurons[synapse]), int(postsynapticNeurons[synapse])
        if not reaches(target, source, outNeighbours):
            keep[synapse] = True
            outNeighbours[source].add(target)
    if not isLoopFree(neuronCount, presynapticNeurons[keep], postsynapticNeurons[keep]):
        raise RuntimeError("loop removal left a loop")
    return keep


def shortestLoopThrough(synapse, presynapticNeurons, postsynapticNeurons, kept, outgoingSynapses):
    """The synapses of a shortest loop through `synapse` that uses only kept synapses besides it, or None."""
    start, goal = int(postsynapticNeurons[synapse]), int(presynapticNeurons[synapse])
    if start == goal:
        return [synapse]
    arrivedBy, frontier = {start: None}, [start]
    while frontier:
        nextFrontier = []
        for neuron in frontier:
            for nextSynapse in outgoingSynapses[neuron]:
                target = int(postsynapticNeurons[nextSynapse])
                if kept[nextSynapse] and target not in arrivedBy:
                    arrivedBy[target] = nextSynapse
                    if target == goal:
                        loop = [synapse]
                        while arrivedBy[target] is not None:
                            loop.append(arrivedBy[target])
                            target = int(presynapticNeurons[arrivedBy[target]])
                        return loop
                    nextFrontier.append(target)
        frontier = nextFrontier
    return None


def minimumLoopFreeSynapses(neuronCount, presynapticNeurons, postsynapticNeurons, timeLimitSeconds = 3600):
    """The exact minimum, as a mask of the kept synapses: an integer program with one variable per synapse
    (1 = removed), minimising the number removed, with at least one synapse removed from every loop. The loops are
    added as they are found: a shortest loop through every synapse to start with, then, after each solution, a
    shortest loop through every kept synapse that still has one, until the kept synapses have no loop. That last
    solution is the minimum: no smaller set breaks even the loops listed so far, and it breaks them all. Used to make
    loop_removals.json; the run does not solve."""
    presynapticNeurons = numpy.asarray(presynapticNeurons, numpy.int64)
    postsynapticNeurons = numpy.asarray(postsynapticNeurons, numpy.int64)
    synapseCount = len(presynapticNeurons)
    outgoingSynapses = [[] for _ in range(neuronCount)]
    for synapse in range(synapseCount):
        outgoingSynapses[presynapticNeurons[synapse]].append(synapse)

    def loopsThrough(synapses, kept):
        """The shortest loop through each of the synapses that has one, using kept synapses (as sorted tuples)."""
        found = set()
        for synapse in synapses:
            loop = shortestLoopThrough(synapse, presynapticNeurons, postsynapticNeurons, kept, outgoingSynapses)
            if loop is not None:
                found.add(tuple(sorted(loop)))
        return found

    # Start from a shortest loop through every synapse
    kept = numpy.ones(synapseCount, bool)
    listedLoops = loopsThrough(range(synapseCount), kept)
    while listedLoops:
        # Remove the fewest synapses so that each listed loop loses at least one (exact: no relative gap)
        rows = sorted(listedLoops)
        constraintMatrix = scipy.sparse.csr_matrix(
            (
                numpy.ones(sum(len(loop) for loop in rows)),
                (numpy.repeat(numpy.arange(len(rows)), [len(loop) for loop in rows]), numpy.concatenate(rows))
            ),
            shape = (len(rows), synapseCount)
        )
        result = scipy.optimize.milp(
            numpy.ones(synapseCount),
            integrality = numpy.ones(synapseCount),
            bounds = scipy.optimize.Bounds(0, 1),
            constraints = scipy.optimize.LinearConstraint(constraintMatrix, 1, numpy.inf),
            options = {"mip_rel_gap": 0, "time_limit": timeLimitSeconds}
        )
        if result.status != 0:
            raise RuntimeError(f"minimum loop removal: {result.message}")

        # Stop once the kept synapses have no loop; else list the loops they still have and solve again
        kept = result.x < 0.5
        newLoops = loopsThrough(numpy.flatnonzero(kept).tolist(), kept)
        if not newLoops:
            break
        listedLoops |= newLoops
    return kept


def synapseFingerprint(neuronCount, presynapticNeurons, postsynapticNeurons):
    """A short hash of the network: its neuron count and its (pre, post) synapse pairs in sorted order."""
    pairs = numpy.unique(numpy.stack([presynapticNeurons, postsynapticNeurons], 1).astype("<i8"), axis = 0)
    return hashlib.sha256(numpy.array([neuronCount], "<i8").tobytes() + pairs.tobytes()).hexdigest()[:16]


def storedRemovals():
    """The stored exact minimum of each run liquid (loop_removals.json), keyed by its synapse fingerprint."""
    with open(STORED_REMOVALS_PATH) as file:
        return json.load(file)


def removedSynapsesCloseLoops(neuronCount, presynapticNeurons, postsynapticNeurons, keep):
    """Whether every removed synapse would close a loop if it alone were put back: none was removed needlessly."""
    outNeighbours = [set() for _ in range(neuronCount)]
    for synapse in numpy.flatnonzero(keep).tolist():
        outNeighbours[int(presynapticNeurons[synapse])].add(int(postsynapticNeurons[synapse]))
    return all(
        reaches(int(postsynapticNeurons[synapse]), int(presynapticNeurons[synapse]), outNeighbours)
        for synapse in numpy.flatnonzero(~keep).tolist()
    )


def keptSynapses(neuronCount, presynapticNeurons, postsynapticNeurons):
    """(mask of the kept synapses, method): the stored exact minimum when this network has one, else the
    heuristic."""
    presynapticNeurons = numpy.asarray(presynapticNeurons, numpy.int64)
    postsynapticNeurons = numpy.asarray(postsynapticNeurons, numpy.int64)
    stored = storedRemovals().get(synapseFingerprint(neuronCount, presynapticNeurons, postsynapticNeurons))
    if stored is None:
        return heuristicLoopFreeSynapses(neuronCount, presynapticNeurons, postsynapticNeurons), "heuristic"
    removedPairs = {tuple(pair) for pair in stored["removed"]}
    pairs = zip(presynapticNeurons.tolist(), postsynapticNeurons.tolist())
    keep = numpy.array([pair not in removedPairs for pair in pairs], bool)
    loopFree = isLoopFree(neuronCount, presynapticNeurons[keep], postsynapticNeurons[keep])
    if int((~keep).sum()) != len(removedPairs) or not loopFree:
        raise RuntimeError("the stored loop removal does not fit this liquid")
    return keep, "stored exact minimum"
