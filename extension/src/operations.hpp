#ifndef OPERATIONS_H
#define OPERATIONS_H

#include <vector>
#include "geometry.hpp"
#include "grid.hpp"

namespace snail {
namespace operations {

/// Test if a coordinate falls within grid bounds
bool pointInBounds(const geometry::Coord &pt, const grid::Grid &raster);

/// A cell of a grid, by column i and row j.
///
/// The splitters cut along the grid lines wherever a feature goes, beyond
/// the grid's edges too, so the cell a piece lies in may be outside the grid:
/// a column or row that is negative, or past the last one. inGrid says which.
struct Cell {
  int64_t i = 0;
  int64_t j = 0;

  bool operator==(const Cell &other) const { return i == other.i && j == other.j; }
  bool operator!=(const Cell &other) const { return !(*this == other); }
};

/// Whether a cell is one of the grid's own
inline bool inGrid(const Cell &cell, const grid::Grid &grid) {
  return cell.i >= 0 && cell.j >= 0 && static_cast<std::size_t>(cell.i) < grid.ncols &&
         static_cast<std::size_t>(cell.j) < grid.nrows;
}

/// The cell a point lies in. A point on a grid line belongs to the cell on
/// the side of increasing column or row, as a piece running along one does.
/// A point with a non-finite coordinate lies in no cell, and comes back as
/// column and row -1, which is outside every grid.
Cell pointCell(const geometry::Coord &point, const grid::Grid &grid);

/// A run of coordinates someone else owns.
///
/// Splitting reads its input once and keeps no reference to it, so it has no
/// need of a container. Taking a span instead lets a caller whose coordinates
/// already sit in a buffer - the interleaved xy buffer of a GeoArrow array,
/// which is laid out exactly as a vector of Coord would be - hand them over
/// without copying them into one first.
struct CoordSpan {
  const geometry::Coord *data = nullptr;
  std::size_t count = 0;

  CoordSpan() = default;
  CoordSpan(const geometry::Coord *data, std::size_t count)
      : data(data), count(count) {}
  /// implicit, so a caller that does hold a vector passes it unchanged
  CoordSpan(const std::vector<geometry::Coord> &coordinates)
      : data(coordinates.data()), count(coordinates.size()) {}

  std::size_t size() const { return count; }
  bool empty() const { return count == 0; }
  const geometry::Coord &operator[](std::size_t i) const { return data[i]; }
  const geometry::Coord *begin() const { return data; }
  const geometry::Coord *end() const { return data + count; }
};

/// Linestring pieces held as flat arrays: every piece's points concatenated
/// in order, piece p spanning [offsets[p], offsets[p + 1]). The offsets
/// carry a closing entry, so there is one more of them than there are
/// pieces. As with PolygonPieces, this is the layout shapely consumes.
///
/// Offsets are 32-bit signed because that is what a plain Arrow list takes:
/// holding them in the width they will be read at means a whole batch of
/// pieces can be handed to Arrow as it stands, rather than converted one at
/// a time on the way out.
struct LinePieces {
  std::vector<geometry::Coord> coordinates;
  std::vector<int32_t> offsets;
  /// the cell each piece lies in
  std::vector<Cell> cells;

  LinePieces() : offsets{0} {}

  std::size_t size() const { return offsets.size() - 1; }

  /// Close off the piece whose points have just been appended, in `cell`
  void endPiece(Cell cell) {
    offsets.push_back(static_cast<int32_t>(coordinates.size()));
    cells.push_back(cell);
  }

  /// Empty it, keeping the capacity
  void clear() {
    coordinates.clear();
    offsets.assign(1, 0);
    cells.clear();
  }
};

/// Split a linestring along the lines of a raster grid, so that each piece
/// lies within a single grid cell, which is recorded with it. Consecutive
/// pieces meet at the point where the line leaves one cell for the next, and
/// together they are the line: the split conserves its length and its
/// endpoints.
///
/// If `bounded`, the line is cut only within the grid: each stretch outside
/// it is one piece, recorded in the cell its first segment lies in, which is
/// outside the grid.
///
/// Pieces are *appended* to `out`, and their offsets are recorded against
/// whatever it already holds, so splitting a whole column of linestrings
/// into one `LinePieces` needs no concatenating afterwards. A line that
/// degenerates to fewer than two distinct points appends nothing.
void splitLineStringGrid(CoordSpan coordinates, const grid::Grid &grid,
                         bool bounded, LinePieces &out);

/// As above, for a caller that wants only this line's pieces
LinePieces splitLineStringGrid(CoordSpan coordinates, const grid::Grid &grid,
                               bool bounded = false);

/// Polygon pieces held as flat arrays: every ring's points concatenated in
/// order, with the rings of a polygon contiguous and its exterior ring
/// first. Ring r spans coordinates [ring_offsets[r], ring_offsets[r + 1]);
/// polygon p spans rings [polygon_offsets[p], polygon_offsets[p + 1]).
/// Both offset arrays carry a closing entry, so they are one longer than
/// the number of rings and of polygons respectively.
///
/// This is the layout shapely and GeoArrow consume directly, and it avoids
/// allocating per piece: a polygon split over a large grid is mostly whole
/// cells, and those are appended here without allocating at all.
/// Offsets are 32-bit signed for the same reason as LinePieces'.
struct PolygonPieces {
  std::vector<geometry::Coord> coordinates;
  std::vector<int32_t> ring_offsets;
  std::vector<int32_t> polygon_offsets;
  /// the cell each piece lies in
  std::vector<Cell> cells;

  PolygonPieces() : ring_offsets{0}, polygon_offsets{0} {}

  std::size_t size() const { return polygon_offsets.size() - 1; }

  /// Close off the ring whose points have just been appended
  void endRing() {
    ring_offsets.push_back(static_cast<int32_t>(coordinates.size()));
  }

  /// Close off the polygon whose rings have just been ended, in `cell`
  void endPolygon(Cell cell) {
    polygon_offsets.push_back(static_cast<int32_t>(ring_offsets.size() - 1));
    cells.push_back(cell);
  }

  /// Empty it, keeping the capacity
  void clear() {
    coordinates.clear();
    ring_offsets.assign(1, 0);
    polygon_offsets.assign(1, 0);
    cells.clear();
  }
};

/// Split a valid polygon along the lines of a raster grid.
///
/// Rings are passed exterior first, then any interior rings (holes); each
/// ring may be closed or open (closure is applied) and in either winding
/// order (orientation is normalised internally). Produces one polygon piece
/// per covered region of a grid cell; every piece lies within a single cell,
/// which is recorded with it.
///
/// As with linestrings, pieces are *appended* to `out` with their offsets
/// recorded against what it already holds. A degenerate polygon appends
/// nothing.
void splitPolygonGridPieces(const std::vector<CoordSpan> &rings,
                            const grid::Grid &grid, PolygonPieces &out);

/// As above, for a caller that wants only this polygon's pieces
PolygonPieces splitPolygonGridPieces(const std::vector<CoordSpan> &rings,
                                     const grid::Grid &grid);

/// As above, taking rings that are already in their own vectors
PolygonPieces
splitPolygonGridPieces(const std::vector<std::vector<geometry::Coord>> &rings,
                       const grid::Grid &grid);

/// As splitPolygonGridPieces, returning each piece as its own Polygon
std::vector<geometry::Polygon>
splitPolygonGrid(const std::vector<std::vector<geometry::Coord>> &rings,
                 const grid::Grid &grid);

} // namespace operations
} // namespace snail

#endif // OPERATIONS_H
