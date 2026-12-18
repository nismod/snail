/// Tests for the GeoArrow layer: reading arrays, splitting them, writing the
/// pieces back.
///
/// The Python suite covers this through the extension, which is the only way
/// it could be reached while it lived beside the pybind11 bindings. These go
/// at it directly, so a failure points at the Arrow code rather than at a
/// round trip through geopandas - and so the cases that are awkward to build
/// from Python (a batch whose WKB is hand-written, a schema with no
/// extension name) can be built as they are.

#include <catch.hpp>
#include <cstring>
#include <string>
#include <vector>

#include "geoarrow_arrays.hpp"

using snail::geoarrow::BatchData;
using snail::geoarrow::Encoding;
using snail::geoarrow::exportArray;
using snail::geoarrow::exportSchema;
using snail::geoarrow::GeometryType;
using snail::geoarrow::NativeReader;
using snail::geoarrow::splitMixedBatch;
using snail::geoarrow::splitWkbBatch;
using snail::geoarrow::WkbReader;

namespace {

snail::grid::Grid unitGrid(int cells = 4) {
  return snail::grid::Grid(cells, cells, snail::transform::Affine());
}

/// A little-endian WKB writer, so that the tests state their input as bytes
/// rather than borrowing the code under test to produce it
struct Wkb {
  std::vector<uint8_t> bytes;

  void u8(uint8_t v) { bytes.push_back(v); }
  void u32(uint32_t v) {
    for (int i = 0; i < 4; i++) {
      bytes.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xff));
    }
  }
  void f64(double v) {
    uint8_t raw[8];
    std::memcpy(raw, &v, 8);
    bytes.insert(bytes.end(), raw, raw + 8);
  }
  /// every geometry begins with a byte order flag and a type code
  void header(uint32_t type) {
    u8(1);
    u32(type);
  }
  void point(double x, double y) {
    header(1);
    f64(x);
    f64(y);
  }
  void lineString(const std::vector<std::pair<double, double>> &points) {
    header(2);
    u32(static_cast<uint32_t>(points.size()));
    for (const auto &p : points) {
      f64(p.first);
      f64(p.second);
    }
  }
  void ring(const std::vector<std::pair<double, double>> &points) {
    u32(static_cast<uint32_t>(points.size()));
    for (const auto &p : points) {
      f64(p.first);
      f64(p.second);
    }
  }
  void emptyCollection() {
    header(7);
    u32(0);
  }
};

/// A geoarrow.wkb array over the given blobs, and a reader positioned on it
class WkbColumn {
public:
  explicit WkbColumn(const std::vector<Wkb> &geometries,
                     bool trailing_null = false) {
    ArrowSchemaInit(schema.get());
    REQUIRE(ArrowSchemaSetType(schema.get(), NANOARROW_TYPE_BINARY) ==
            NANOARROW_OK);
    nanoarrow::UniqueBuffer metadata;
    REQUIRE(ArrowMetadataBuilderInit(metadata.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowMetadataBuilderAppend(
                metadata.get(), ArrowCharView("ARROW:extension:name"),
                ArrowCharView("geoarrow.wkb")) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetMetadata(
                schema.get(),
                reinterpret_cast<const char *>(metadata->data)) ==
            NANOARROW_OK);

    REQUIRE(ArrowArrayInitFromSchema(array.get(), schema.get(), nullptr) ==
            NANOARROW_OK);
    REQUIRE(ArrowArrayStartAppending(array.get()) == NANOARROW_OK);
    for (const Wkb &geometry : geometries) {
      ArrowBufferView view;
      view.data.as_uint8 = geometry.bytes.data();
      view.size_bytes = static_cast<int64_t>(geometry.bytes.size());
      REQUIRE(ArrowArrayAppendBytes(array.get(), view) == NANOARROW_OK);
    }
    if (trailing_null) {
      REQUIRE(ArrowArrayAppendNull(array.get(), 1) == NANOARROW_OK);
    }
    REQUIRE(ArrowArrayFinishBuildingDefault(array.get(), nullptr) ==
            NANOARROW_OK);

    reader.init(schema.get());
    reader.setArray(array.get());
    count = array->length;
  }

  WkbReader &get() { return reader; }
  int64_t size() const { return count; }
  const ArrowSchema *arrowSchema() const { return schema.get(); }

private:
  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  WkbReader reader;
  int64_t count = 0;
};

/// The blobs a mixed split wrote, as bytes
std::vector<std::vector<uint8_t>> writtenPieces(BatchData &&data) {
  nanoarrow::UniqueArray array;
  exportArray(std::move(data), array.get());

  const ArrowArray *geometry = array->children[0];
  const auto *offsets = static_cast<const int32_t *>(geometry->buffers[1]);
  const auto *values = static_cast<const uint8_t *>(geometry->buffers[2]);
  std::vector<std::vector<uint8_t>> pieces;
  for (int64_t i = 0; i < geometry->length; i++) {
    pieces.emplace_back(values + offsets[i], values + offsets[i + 1]);
  }
  return pieces;
}

/// The geometry type code in a WKB blob's header
uint32_t typeOf(const std::vector<uint8_t> &blob) {
  REQUIRE(blob.size() >= 5);
  uint32_t type = 0;
  std::memcpy(&type, blob.data() + 1, 4);
  return type;
}

} // namespace

TEST_CASE("A WKB column reports itself as WKB-encoded", "[geoarrow]") {
  Wkb line;
  line.lineString({{0.5, 0.5}, {3.5, 0.5}});
  WkbColumn column({line});

  REQUIRE(snail::geoarrow::checkGeometrySchema(
              column.arrowSchema(), GeometryType::linestring) == Encoding::wkb);
  REQUIRE(snail::geoarrow::metadataValue(column.arrowSchema()->metadata,
                                         "ARROW:extension:name") ==
          "geoarrow.wkb");
  REQUIRE(snail::geoarrow::metadataValue(column.arrowSchema()->metadata,
                                         "nothing:here") == "");
}

TEST_CASE("A typed WKB split refuses a geometry of another type",
          "[geoarrow]") {
  Wkb line;
  line.lineString({{0.5, 0.5}, {3.5, 0.5}});
  Wkb point;
  point.point(2.5, 2.5);
  WkbColumn column({line, point});

  BatchData out;
  out.type = GeometryType::linestring;
  // the row index is what a caller cannot work out for itself, since a WKB
  // column does not say which of its geometries is which
  REQUIRE_THROWS_WITH(
      splitWkbBatch(column.get(), column.size(), GeometryType::linestring,
                    unitGrid(), false, 0, out),
      Catch::Contains("Point") && Catch::Contains("row 1"));
}

TEST_CASE("A mixed split takes each geometry on its own terms", "[geoarrow]") {
  Wkb point;
  point.point(2.5, 2.5);
  Wkb line;
  line.lineString({{0.5, 0.5}, {3.5, 0.5}});
  Wkb empty;
  empty.emptyCollection();
  WkbColumn column({point, line, empty});

  BatchData out;
  out.type = GeometryType::mixed;
  splitMixedBatch(column.get(), column.size(), unitGrid(), false, 0, out);

  // the point is not split, the line crosses x = 1, 2 and 3, and the empty
  // collection comes back as itself
  REQUIRE(out.size() == 6);
  REQUIRE(out.parents == std::vector<int64_t>{0, 1, 1, 1, 1, 2});

  auto pieces = writtenPieces(std::move(out));
  REQUIRE(pieces.size() == 6);
  REQUIRE(typeOf(pieces[0]) == 1); // Point
  for (std::size_t i = 1; i < 5; i++) {
    REQUIRE(typeOf(pieces[i]) == 2); // LineString
  }
  REQUIRE(typeOf(pieces[5]) == 7); // GeometryCollection
  // an empty collection is a header and a count of zero, nothing more
  REQUIRE(pieces[5].size() == 9);
}

TEST_CASE("A split numbers each geometry's pieces and records their cells", "[geoarrow]") {
  Wkb point;
  point.point(2.5, 1.5);
  Wkb line;
  line.lineString({{0.5, 0.5}, {3.5, 0.5}});
  Wkb outside;
  outside.point(5.5, 0.5);
  Wkb empty;
  empty.emptyCollection();
  WkbColumn column({point, line, outside, empty});

  BatchData out;
  out.type = GeometryType::mixed;
  splitMixedBatch(column.get(), column.size(), unitGrid(), false, 10, out);

  // cells outside the grid, and an empty geometry's, are -1
  REQUIRE(out.parents == std::vector<int64_t>{10, 11, 11, 11, 11, 12, 13});
  REQUIRE(out.split_ids == std::vector<int64_t>{0, 0, 1, 2, 3, 0, 0});
  REQUIRE(out.cell_i == std::vector<int64_t>{2, 0, 1, 2, 3, -1, -1});
  REQUIRE(out.cell_j == std::vector<int64_t>{1, 0, 0, 0, 0, -1, -1});

  // and the exported batch carries them as columns
  nanoarrow::UniqueArray array;
  exportArray(std::move(out), array.get());
  REQUIRE(array->n_children == 5);
  const auto *split_ids = static_cast<const int64_t *>(array->children[2]->buffers[1]);
  const auto *cell_i = static_cast<const int64_t *>(array->children[3]->buffers[1]);
  REQUIRE(array->children[2]->length == 7);
  REQUIRE(split_ids[4] == 3);
  REQUIRE(cell_i[4] == 3);
}

TEST_CASE("A typed split records cells beyond the grid as -1", "[geoarrow]") {
  Wkb line;
  line.lineString({{-1.5, 0.5}, {1.5, 0.5}});
  WkbColumn column({line});

  BatchData out;
  out.type = GeometryType::linestring;
  splitWkbBatch(column.get(), column.size(), GeometryType::linestring, unitGrid(2), false, 0, out);

  // crossing x = -1, 0 and 1: two pieces outside the grid, two inside
  REQUIRE(out.split_ids == std::vector<int64_t>{0, 1, 2, 3});
  REQUIRE(out.cell_i == std::vector<int64_t>{-1, -1, 0, 1});
  REQUIRE(out.cell_j == std::vector<int64_t>{-1, -1, 0, 0});
}

TEST_CASE("A mixed split explodes multi-part geometries", "[geoarrow]") {
  Wkb multi;
  multi.header(5); // MultiLineString
  multi.u32(2);
  multi.lineString({{0.5, 0.5}, {2.5, 0.5}});
  multi.lineString({{0.5, 2.5}, {2.5, 2.5}});
  WkbColumn column({multi});

  BatchData out;
  out.type = GeometryType::mixed;
  splitMixedBatch(column.get(), column.size(), unitGrid(), false, 0, out);

  // three pieces per part, and both parts came out of the one row
  REQUIRE(out.size() == 6);
  REQUIRE(out.parents == std::vector<int64_t>(6, 0));
  for (const auto &piece : writtenPieces(std::move(out))) {
    REQUIRE(typeOf(piece) == 2);
  }
}

TEST_CASE("A mixed split recurses through geometry collections", "[geoarrow]") {
  Wkb nested;
  nested.header(7); // GeometryCollection
  nested.u32(1);
  nested.header(7); // holding another
  nested.u32(2);
  nested.point(1.5, 1.5);
  nested.lineString({{0.5, 0.5}, {2.5, 0.5}});
  WkbColumn column({nested});

  BatchData out;
  out.type = GeometryType::mixed;
  splitMixedBatch(column.get(), column.size(), unitGrid(), false, 0, out);

  auto pieces = writtenPieces(std::move(out));
  REQUIRE(pieces.size() == 4);
  REQUIRE(typeOf(pieces[0]) == 1); // the Point, unsplit
  for (std::size_t i = 1; i < 4; i++) {
    REQUIRE(typeOf(pieces[i]) == 2); // the LineString, in three pieces
  }
}

TEST_CASE("A mixed split splits polygons with their holes", "[geoarrow]") {
  Wkb polygon;
  polygon.header(3); // Polygon
  polygon.u32(2);    // exterior and one hole
  polygon.ring({{0.2, 0.2}, {3.8, 0.2}, {3.8, 3.8}, {0.2, 3.8}, {0.2, 0.2}});
  polygon.ring({{1.2, 1.2}, {1.2, 2.8}, {2.8, 2.8}, {2.8, 1.2}, {1.2, 1.2}});
  WkbColumn column({polygon});

  BatchData out;
  out.type = GeometryType::mixed;
  splitMixedBatch(column.get(), column.size(), unitGrid(), false, 0, out);

  REQUIRE(out.size() > 0);
  for (const auto &piece : writtenPieces(std::move(out))) {
    REQUIRE(typeOf(piece) == 3);
  }
}

TEST_CASE("The exported schema declares its encoding and no nulls",
          "[geoarrow]") {
  struct Expected {
    GeometryType type;
    const char *name;
    const char *format;
  };
  const Expected cases[] = {
      {GeometryType::linestring, "geoarrow.linestring", "+l"},
      {GeometryType::polygon, "geoarrow.polygon", "+l"},
      {GeometryType::mixed, "geoarrow.wkb", "z"},
  };

  for (const Expected &expected : cases) {
    nanoarrow::UniqueSchema schema;
    exportSchema(expected.type, nullptr, schema.get());

    REQUIRE(std::string(schema->format) == "+s");
    REQUIRE(schema->n_children == 5);
    const ArrowSchema *geometry = schema->children[0];
    REQUIRE(std::string(geometry->name) == "geometry");
    REQUIRE(std::string(geometry->format) == expected.format);
    REQUIRE(snail::geoarrow::metadataValue(geometry->metadata, "ARROW:extension:name") == expected.name);
    // a split never produces a null, at any level
    REQUIRE((geometry->flags & ARROW_FLAG_NULLABLE) == 0);
    const char *integers[] = {"parent", "split_id", "cell_i", "cell_j"};
    for (int c = 0; c < 4; c++) {
      const ArrowSchema *column = schema->children[1 + c];
      REQUIRE(std::string(column->name) == integers[c]);
      REQUIRE(std::string(column->format) == "l");
      REQUIRE((column->flags & ARROW_FLAG_NULLABLE) == 0);
    }
  }
}

TEST_CASE("A null geometry is refused rather than dropped", "[geoarrow]") {
  // Dropping it would lose the row silently, and geoarrow-c reports a null
  // through a visitor callback that does nothing unless it is given one.
  Wkb line;
  line.lineString({{0.5, 0.5}, {3.5, 0.5}});
  WkbColumn column({line}, /*trailing_null=*/true);

  BatchData out;
  out.type = GeometryType::mixed;
  REQUIRE_THROWS_WITH(
      splitMixedBatch(column.get(), column.size(), unitGrid(), false, 0, out),
      Catch::Contains("null") && Catch::Contains("row 1"));
}

namespace {

/// A geoarrow.linestring array built by hand, so that a test can put the
/// coordinate array's own slice offset where pyarrow would not
class NativeColumn {
public:
  /// `pad` leading vertices are written into the coordinate buffer and then
  /// sliced off by giving the fixed-size list an offset - an array Arrow
  /// permits and a reader has to account for
  NativeColumn(const std::vector<std::vector<std::pair<double, double>>> &lines,
               int64_t pad = 0) {
    ArrowSchemaInit(schema.get());
    REQUIRE(ArrowSchemaSetType(schema.get(), NANOARROW_TYPE_LIST) ==
            NANOARROW_OK);
    REQUIRE(ArrowSchemaSetTypeFixedSize(schema->children[0],
                                        NANOARROW_TYPE_FIXED_SIZE_LIST, 2) ==
            NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(schema->children[0], "vertices") ==
            NANOARROW_OK);
    REQUIRE(ArrowSchemaSetType(schema->children[0]->children[0],
                               NANOARROW_TYPE_DOUBLE) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(schema->children[0]->children[0], "xy") ==
            NANOARROW_OK);

    for (int64_t i = 0; i < pad; i++) {
      xy.push_back(-999.0);
      xy.push_back(-999.0);
    }
    offsets.push_back(0);
    for (const auto &line : lines) {
      for (const auto &point : line) {
        xy.push_back(point.first);
        xy.push_back(point.second);
      }
      offsets.push_back(static_cast<int32_t>(offsets.back() + line.size()));
    }

    xy_child.length = static_cast<int64_t>(xy.size());
    xy_child.n_buffers = 2;
    xy_buffers[0] = nullptr;
    xy_buffers[1] = xy.data();
    xy_child.buffers = xy_buffers;
    xy_child.null_count = 0;

    vertices.length = static_cast<int64_t>(xy.size() / 2) - pad;
    vertices.offset = pad;
    vertices.n_buffers = 1;
    vertices_buffers[0] = nullptr;
    vertices.buffers = vertices_buffers;
    vertices.n_children = 1;
    vertices_children[0] = &xy_child;
    vertices.children = vertices_children;
    vertices.null_count = 0;

    array.length = static_cast<int64_t>(offsets.size()) - 1;
    array.n_buffers = 2;
    array_buffers[0] = nullptr;
    array_buffers[1] = offsets.data();
    array.buffers = array_buffers;
    array.n_children = 1;
    array_children[0] = &vertices;
    array.children = array_children;
    array.null_count = 0;
  }

  const ArrowSchema *arrowSchema() const { return schema.get(); }
  const ArrowArray *arrowArray() const { return &array; }

private:
  nanoarrow::UniqueSchema schema;
  std::vector<double> xy;
  std::vector<int32_t> offsets;
  ArrowArray array{}, vertices{}, xy_child{};
  const void *array_buffers[2]{}, *vertices_buffers[1]{}, *xy_buffers[2]{};
  ArrowArray *array_children[1]{}, *vertices_children[1]{};
};

/// A geoarrow.polygon array built by hand, so that a test can put a slice
/// offset on the *rings* array - a level pyarrow will not slice on its own
class NativePolygonColumn {
public:
  /// `pad` decoy rings of two vertices each are written at the front and
  /// then sliced off by giving the ring list an offset. The polygon offsets
  /// count from the ring array's own logical start, so they still begin at
  /// 0, and a reader that forgets the offset lands on the decoys.
  NativePolygonColumn(
      const std::vector<std::vector<std::pair<double, double>>> &rings_in,
      int64_t pad) {
    ArrowSchemaInit(schema.get());
    REQUIRE(ArrowSchemaSetType(schema.get(), NANOARROW_TYPE_LIST) ==
            NANOARROW_OK);
    ArrowSchema *ring_field = schema->children[0];
    REQUIRE(ArrowSchemaSetType(ring_field, NANOARROW_TYPE_LIST) ==
            NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(ring_field, "rings") == NANOARROW_OK);
    ArrowSchema *vertex_field = ring_field->children[0];
    REQUIRE(ArrowSchemaSetTypeFixedSize(
                vertex_field, NANOARROW_TYPE_FIXED_SIZE_LIST, 2) ==
            NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(vertex_field, "vertices") == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetType(vertex_field->children[0],
                               NANOARROW_TYPE_DOUBLE) == NANOARROW_OK);
    REQUIRE(ArrowSchemaSetName(vertex_field->children[0], "xy") ==
            NANOARROW_OK);

    ring_offsets.push_back(0);
    for (int64_t i = 0; i < pad; i++) {
      xy.insert(xy.end(), {-999.0, -999.0, -999.0, -999.0});
      ring_offsets.push_back(static_cast<int32_t>(ring_offsets.back() + 2));
    }
    for (const auto &ring : rings_in) {
      for (const auto &point : ring) {
        xy.push_back(point.first);
        xy.push_back(point.second);
      }
      ring_offsets.push_back(
          static_cast<int32_t>(ring_offsets.back() + ring.size()));
    }
    // one polygon holding every real ring, counted from the slice's start
    polygon_offsets = {0, static_cast<int32_t>(rings_in.size())};

    xy_child.length = static_cast<int64_t>(xy.size());
    xy_child.n_buffers = 2;
    xy_buffers[1] = xy.data();
    xy_child.buffers = xy_buffers;
    xy_child.null_count = 0;

    vertices.length = static_cast<int64_t>(xy.size() / 2);
    vertices.n_buffers = 1;
    vertices.buffers = vertices_buffers;
    vertices.n_children = 1;
    vertices_children[0] = &xy_child;
    vertices.children = vertices_children;
    vertices.null_count = 0;

    rings.length = static_cast<int64_t>(rings_in.size());
    rings.offset = pad;
    rings.n_buffers = 2;
    rings_buffers[1] = ring_offsets.data();
    rings.buffers = rings_buffers;
    rings.n_children = 1;
    rings_children[0] = &vertices;
    rings.children = rings_children;
    rings.null_count = 0;

    array.length = 1;
    array.n_buffers = 2;
    array_buffers[1] = polygon_offsets.data();
    array.buffers = array_buffers;
    array.n_children = 1;
    array_children[0] = &rings;
    array.children = array_children;
    array.null_count = 0;
  }

  const ArrowSchema *arrowSchema() const { return schema.get(); }
  const ArrowArray *arrowArray() const { return &array; }

private:
  nanoarrow::UniqueSchema schema;
  std::vector<double> xy;
  std::vector<int32_t> ring_offsets, polygon_offsets;
  ArrowArray array{}, rings{}, vertices{}, xy_child{};
  const void *array_buffers[2]{}, *rings_buffers[2]{}, *vertices_buffers[1]{},
      *xy_buffers[2]{};
  ArrowArray *array_children[1]{}, *rings_children[1]{},
      *vertices_children[1]{};
};

} // namespace

TEST_CASE("A sliced coordinate array is read from the right place",
          "[geoarrow]") {
  // A list's offsets are logical indices into its child, so the child's own
  // slice offset has to be added to them. geoarrow-c records each level's
  // offset in the array view and leaves its coordinate pointers unshifted
  // for the consumer to apply; NativeReader::setArray applies the innermost
  // one to the pointers themselves, and this is the case that says so.
  NativeReader reader;
  NativeColumn column({{{0.5, 0.5}, {1.5, 1.5}, {2.5, 2.5}}}, /*pad=*/2);
  reader.init(column.arrowSchema(), GeometryType::linestring);
  reader.setArray(column.arrowArray());

  REQUIRE(reader.length() == 1);
  auto vertices = reader.vertices(0);
  REQUIRE(vertices.size() == 3);
  REQUIRE(vertices[0].x == 0.5);
  REQUIRE(vertices[0].y == 0.5);
  REQUIRE(vertices[2].x == 2.5);
  REQUIRE(vertices[2].y == 2.5);
}

TEST_CASE("A sliced ring array is read from the right rings", "[geoarrow]") {
  // The same rule one level up: a polygon's offsets index the ring array
  // logically, so the ring array's own slice offset has to be added before
  // its offsets buffer is read. Forgetting it lands on the decoy rings.
  NativeReader reader;
  NativePolygonColumn column({{{0.5, 0.5}, {2.5, 0.5}, {2.5, 2.5}}}, /*pad=*/1);
  reader.init(column.arrowSchema(), GeometryType::polygon);
  reader.setArray(column.arrowArray());

  REQUIRE(reader.length() == 1);
  std::vector<snail::operations::CoordSpan> rings;
  std::vector<snail::geoarrow::linestr> scratch;
  reader.rings(0, rings, scratch);

  REQUIRE(rings.size() == 1);
  REQUIRE(rings[0].size() == 3);
  REQUIRE(rings[0][0].x == 0.5);
  REQUIRE(rings[0][0].y == 0.5);
  REQUIRE(rings[0][2].x == 2.5);
  REQUIRE(rings[0][2].y == 2.5);
}
