// Copyright (C) 2008 Danil Kirsanov, MIT License
// Hardened and adapted for C++17 const-safe Mesh sharing in TVB.

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "geodesic_constants.hpp"
#include "geodesic_memory.hpp"
#include "geodesic_mesh_elements.hpp"

namespace tvb::geodesic_internal {

class Mesh {
 public:
  Mesh() = default;
  ~Mesh() = default;

  Mesh(const Mesh&) = delete;
  Mesh& operator=(const Mesh&) = delete;
  Mesh(Mesh&&) = delete;
  Mesh& operator=(Mesh&&) = delete;

  void initialize_mesh_data(size_t num_vertices,
                            const double* p,
                            size_t num_faces,
                            const int32_t* tri,
                            bool is_one_indexed = false);

  const std::vector<Vertex>& vertices() const noexcept { return m_vertices; }
  const std::vector<Edge>& edges() const noexcept { return m_edges; }
  const std::vector<Face>& faces() const noexcept { return m_faces; }

  unsigned closest_vertices(const SurfacePoint* p,
                            std::vector<const_vertex_pointer>* storage = nullptr) const;

 private:
  void build_adjacencies();

  void* allocate_pointers(size_t n) { return m_pointer_allocator.allocate(n); }

  std::vector<Vertex> m_vertices;
  std::vector<Edge> m_edges;
  std::vector<Face> m_faces;

  SimpleMemoryAllocator<void*> m_pointer_allocator;
};

inline unsigned Mesh::closest_vertices(const SurfacePoint* p,
                                       std::vector<const_vertex_pointer>* storage) const {
  assert(p != nullptr && p->type() != UNDEFINED_POINT);

  if (p->type() == VERTEX) {
    if (storage != nullptr) {
      storage->push_back(static_cast<const_vertex_pointer>(p->base_element()));
    }
    return 1;
  }
  if (p->type() == FACE) {
    if (storage != nullptr) {
      const auto& adj = p->base_element()->adjacent_vertices();
      storage->push_back(adj[0]);
      storage->push_back(adj[1]);
      storage->push_back(adj[2]);
    }
    return 3;
  }
  if (p->type() == EDGE) {
    const_edge_pointer edge = static_cast<const_edge_pointer>(p->base_element());
    if (storage != nullptr) {
      storage->push_back(edge->adjacent_vertices()[0]);
      storage->push_back(edge->adjacent_vertices()[1]);
      for (unsigned i = 0; i < edge->adjacent_faces().size(); ++i) {
        const_face_pointer face = edge->adjacent_faces()[i];
        storage->push_back(face->opposite_vertex(edge));
      }
    }
    return 2u + edge->adjacent_faces().size();
  }

  assert(0);
  return 0;
}

inline void Mesh::initialize_mesh_data(size_t num_vertices,
                                       const double* p,
                                       size_t num_faces,
                                       const int32_t* tri,
                                       bool is_one_indexed) {
  if (num_vertices > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::overflow_error("Geodesic mesh exceeds maximum supported vertex count");
  }
  if (num_faces > static_cast<size_t>(std::numeric_limits<unsigned>::max() / 3u)) {
    throw std::overflow_error("Geodesic mesh exceeds maximum supported triangle count");
  }
  if (num_vertices > 0 && p == nullptr) {
    throw std::invalid_argument("Geodesic mesh vertex pointer is null");
  }
  if (num_faces > 0 && tri == nullptr) {
    throw std::invalid_argument("Geodesic mesh triangle pointer is null");
  }

  m_vertices.clear();
  m_edges.clear();
  m_faces.clear();

  const size_t block_size = std::clamp<size_t>((num_vertices + num_faces) * 4u, 1024u, 65536u);
  m_pointer_allocator.reset(block_size, 16u);

  m_vertices.resize(num_vertices);
  for (size_t i = 0; i < num_vertices; ++i) {
    Vertex& v = m_vertices[i];
    v.id() = static_cast<unsigned>(i);
    const size_t shift = 3u * i;
    const double vx = p[shift];
    const double vy = p[shift + 1u];
    const double vz = p[shift + 2u];
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
      throw std::invalid_argument("Geodesic mesh vertices contain non-finite coordinates");
    }
    v.x() = vx;
    v.y() = vy;
    v.z() = vz;
  }

  m_faces.resize(num_faces);
  for (size_t i = 0; i < num_faces; ++i) {
    Face& f = m_faces[i];
    f.id() = static_cast<unsigned>(i);
    f.adjacent_vertices().set_allocation(allocate_pointers(3), 3);

    const size_t shift = 3u * i;
    unsigned v_idx[3];
    for (unsigned j = 0; j < 3; ++j) {
      const int32_t raw_idx = tri[shift + j];
      if (is_one_indexed) {
        if (raw_idx < 1 || static_cast<size_t>(raw_idx) > num_vertices) {
          throw std::out_of_range(
              "Geodesic mesh triangle vertex index out of bounds (1-indexed)");
        }
        v_idx[j] = static_cast<unsigned>(raw_idx - 1);
      } else {
        if (raw_idx < 0 || static_cast<size_t>(raw_idx) >= num_vertices) {
          throw std::out_of_range("Geodesic mesh triangle vertex index out of bounds");
        }
        v_idx[j] = static_cast<unsigned>(raw_idx);
      }
      f.adjacent_vertices()[j] = &m_vertices[v_idx[j]];
    }
    if (v_idx[0] == v_idx[1] || v_idx[1] == v_idx[2] || v_idx[0] == v_idx[2]) {
      throw std::invalid_argument(
          "Geodesic mesh contains degenerate triangle with repeated vertices");
    }
  }

  build_adjacencies();
}

inline void Mesh::build_adjacencies() {
  if (m_faces.empty()) {
    m_edges.clear();
    return;
  }

  // Vertex -> adjacent Faces
  std::vector<unsigned> count(m_vertices.size(), 0u);
  for (size_t i = 0; i < m_faces.size(); ++i) {
    Face& f = m_faces[i];
    for (unsigned j = 0; j < 3; ++j) {
      const unsigned vertex_id = f.adjacent_vertices()[j]->id();
      assert(vertex_id < m_vertices.size());
      count[vertex_id]++;
    }
  }

  for (size_t i = 0; i < m_vertices.size(); ++i) {
    Vertex& v = m_vertices[i];
    const unsigned num_adjacent_faces = count[i];
    v.adjacent_faces().set_allocation(allocate_pointers(num_adjacent_faces),
                                      num_adjacent_faces);
  }

  std::fill(count.begin(), count.end(), 0u);
  for (size_t i = 0; i < m_faces.size(); ++i) {
    Face& f = m_faces[i];
    for (unsigned j = 0; j < 3; ++j) {
      vertex_pointer v = f.adjacent_vertices()[j];
      v->adjacent_faces()[count[v->id()]++] = &f;
    }
  }

  // Collect and sort half-edges to construct unique edges.
  std::vector<HalfEdge> half_edges(m_faces.size() * 3u);
  size_t k = 0;
  for (size_t i = 0; i < m_faces.size(); ++i) {
    Face& f = m_faces[i];
    for (unsigned j = 0; j < 3; ++j) {
      half_edges[k].face_id = static_cast<unsigned>(i);
      const unsigned vertex_id_1 = f.adjacent_vertices()[j]->id();
      const unsigned vertex_id_2 = f.adjacent_vertices()[(j + 1u) % 3u]->id();
      half_edges[k].vertex_0 = std::min(vertex_id_1, vertex_id_2);
      half_edges[k].vertex_1 = std::max(vertex_id_1, vertex_id_2);
      ++k;
    }
  }
  std::sort(half_edges.begin(), half_edges.end());

  size_t number_of_edges = 0;
  for (size_t i = 0; i < half_edges.size();) {
    if (i + 2u < half_edges.size() &&
        half_edges[i] == half_edges[i + 1u] &&
        half_edges[i] == half_edges[i + 2u]) {
      throw std::invalid_argument(
          "Geodesic mesh is non-manifold: edge shared by more than 2 triangles");
    }
    ++number_of_edges;
    if (i + 1u < half_edges.size() && half_edges[i] == half_edges[i + 1u]) {
      i += 2u;
    } else {
      i += 1u;
    }
  }

  // Edges -> adjacent Vertices and Faces
  m_edges.resize(number_of_edges);
  unsigned edge_id = 0;
  for (size_t i = 0; i < half_edges.size();) {
    Edge& e = m_edges[edge_id];
    e.id() = edge_id++;

    e.adjacent_vertices().set_allocation(allocate_pointers(2), 2);
    e.adjacent_vertices()[0] = &m_vertices[half_edges[i].vertex_0];
    e.adjacent_vertices()[1] = &m_vertices[half_edges[i].vertex_1];

    const double edge_len =
        e.adjacent_vertices()[0]->distance(e.adjacent_vertices()[1]);
    if (!(edge_len > 1e-50)) {
      throw std::invalid_argument(
          "Geodesic mesh contains degenerate zero-length edge");
    }
    e.length() = edge_len;

    if (i + 1u < half_edges.size() && half_edges[i] == half_edges[i + 1u]) {
      e.adjacent_faces().set_allocation(allocate_pointers(2), 2);
      e.adjacent_faces()[0] = &m_faces[half_edges[i].face_id];
      e.adjacent_faces()[1] = &m_faces[half_edges[i + 1u].face_id];
      i += 2u;
    } else {
      e.adjacent_faces().set_allocation(allocate_pointers(1), 1);
      e.adjacent_faces()[0] = &m_faces[half_edges[i].face_id];
      i += 1u;
    }
  }

  // Vertices -> adjacent Edges
  std::fill(count.begin(), count.end(), 0u);
  for (size_t i = 0; i < m_edges.size(); ++i) {
    Edge& e = m_edges[i];
    count[e.adjacent_vertices()[0]->id()]++;
    count[e.adjacent_vertices()[1]->id()]++;
  }
  for (size_t i = 0; i < m_vertices.size(); ++i) {
    m_vertices[i].adjacent_edges().set_allocation(allocate_pointers(count[i]),
                                                  count[i]);
  }
  std::fill(count.begin(), count.end(), 0u);
  for (size_t i = 0; i < m_edges.size(); ++i) {
    Edge& e = m_edges[i];
    for (unsigned j = 0; j < 2; ++j) {
      vertex_pointer v = e.adjacent_vertices()[j];
      v->adjacent_edges()[count[v->id()]++] = &e;
    }
  }

  // Faces -> adjacent Edges
  for (size_t i = 0; i < m_faces.size(); ++i) {
    m_faces[i].adjacent_edges().set_allocation(allocate_pointers(3), 3);
  }
  count.assign(m_faces.size(), 0u);
  for (size_t i = 0; i < m_edges.size(); ++i) {
    Edge& e = m_edges[i];
    for (unsigned j = 0; j < e.adjacent_faces().size(); ++j) {
      face_pointer f = e.adjacent_faces()[j];
      assert(count[f->id()] < 3u);
      f->adjacent_edges()[count[f->id()]++] = &e;
    }
  }

  // Compute corner angles for all faces.
  for (size_t i = 0; i < m_faces.size(); ++i) {
    Face& f = m_faces[i];
    double abc[3];
    for (unsigned j = 0; j < 3; ++j) {
      for (unsigned idx = 0; idx < 3; ++idx) {
        const_vertex_pointer v = f.adjacent_vertices()[(j + idx) % 3u];
        abc[idx] = f.opposite_edge(v)->length();
      }
      f.corner_angles()[j] = angle_from_edges(abc[0], abc[1], abc[2]);
    }
  }

  // Saddle / boundary classification for vertices.
  std::vector<double> total_vertex_angle(m_vertices.size(), 0.0);
  for (size_t i = 0; i < m_faces.size(); ++i) {
    const Face& f = m_faces[i];
    for (unsigned j = 0; j < 3; ++j) {
      const_vertex_pointer v = f.adjacent_vertices()[j];
      total_vertex_angle[v->id()] += f.corner_angles()[j];
    }
  }

  for (size_t i = 0; i < m_vertices.size(); ++i) {
    Vertex& v = m_vertices[i];
    v.saddle_or_boundary() = (total_vertex_angle[v.id()] > 2.0 * M_PI - 1e-5);
  }

  for (size_t i = 0; i < m_edges.size(); ++i) {
    Edge& e = m_edges[i];
    if (e.is_boundary()) {
      e.adjacent_vertices()[0]->saddle_or_boundary() = true;
      e.adjacent_vertices()[1]->saddle_or_boundary() = true;
    }
  }
}

}  // namespace tvb::geodesic_internal
