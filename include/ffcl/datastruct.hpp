#pragma once

// The data structures: bounds, matrices, union-find, grids, spanning trees and cluster trees. Range images and
// their geometry live in <ffcl/range_image.hpp>.

// Umbrella header: include this instead of the individual headers below.

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"
#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"
#include "ffcl/datastruct/bounds/Segment.hpp"
#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"
#include "ffcl/datastruct/graph/spanning_tree/ComponentShortestEdges.hpp"
#include "ffcl/datastruct/graph/spanning_tree/CoreDistances.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MSTBuilder.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"
#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrixDynamic.hpp"
#include "ffcl/datastruct/tree/LeafVisitor.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterNode.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterTree.hpp"
#include "ffcl/datastruct/tree/kdtree/KDNode.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTreeAlgorithms.hpp"
#include "ffcl/datastruct/tree/kdtree/policy/AxisSelectionPolicy.hpp"
#include "ffcl/datastruct/tree/kdtree/policy/SplittingRulePolicy.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterNode.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"
