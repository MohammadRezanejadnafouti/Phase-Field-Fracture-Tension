// Standalone reconstruction of the uploaded PhaseFieldX SENT mesh.
// This file creates the geometry and generates a new triangular mesh.
//
// Generate:
//   gmsh uploaded_mesh_standalone.geo -2 -format msh4
//        -o mesh_from_standalone_geo.msh

SetFactory("Built-in");

// Target mesh sizes
h      = 0.05;
hcrack = 0.002;

// Unit square with a 0.5-long, 0.002-wide edge notch
Point(1) = {-0.5, -0.5,   0, h};
Point(2) = { 0.5, -0.5,   0, h};
Point(3) = { 0.5,  0.5,   0, h};
Point(4) = {-0.5,  0.5,   0, h};
Point(5) = {-0.5,  0.001, 0, h};
Point(6) = {-0.5, -0.001, 0, h};
Point(7) = { 0.0,  0.0,   0, h};

// Present in the entity table of the uploaded mesh, but not connected
// to the surface boundary.
Point(8) = {0.5, 0.0, 0, h};

Line(1) = {1, 2}; // bottom
Line(2) = {2, 3}; // right
Line(3) = {3, 4}; // top
Line(4) = {4, 5}; // upper-left boundary
Line(5) = {5, 7}; // upper notch face
Line(6) = {7, 6}; // lower notch face
Line(7) = {6, 1}; // lower-left boundary

Curve Loop(5) = {1, 2, 3, 4, 5, 6, 7};
Plane Surface(6) = {5};

// Fine strip along the expected crack path
Field[6] = Box;
Field[6].VIn  = hcrack;
Field[6].VOut = h;
Field[6].XMin = -0.05;
Field[6].XMax =  0.50;
Field[6].YMin = -0.015;
Field[6].YMax =  0.015;

// Transition zone around the fine strip
Field[7] = Box;
Field[7].VIn  = 10*hcrack;
Field[7].VOut = h;
Field[7].XMin = -0.15;
Field[7].XMax =  0.50;
Field[7].YMin = -0.10;
Field[7].YMax =  0.10;

Field[8] = Min;
Field[8].FieldsList = {6, 7};
Background Field = 8;

// Physical groups reconstructed from the uploaded MSH file
Physical Surface("surface", 8) = {6};
Physical Curve("bottom", 9) = {1};
Physical Curve("top", 10) = {3};

// Triangular Frontal-Delaunay mesh
Geometry.Tolerance = 1e-12;
Mesh.Algorithm = 6;
Mesh.MshFileVersion = 4.1;
Mesh.Binary = 0;
Mesh.SaveAll = 0;
