// Resonance Trainer A01 — units mm. OpenSCAD -D 'part="body"' -o body.stl model.scad
// Native coordinates: inlet plate tubes face UP; outlet plate tubes face UP for printing,
// then turn it over about x-axis to assemble. Match the notch on all four pieces.
$fn=120;
part="assembly";
H=55; Ri=[10.9,13.5,11.6];
di=[7.0,4.5,4.8]; Li=[3.0,34.0,29.3];
do_=[4.5,4.5,4.5]; Lo=[36.9,28.0,13.6];
wall=1.45; plate=3; pitchr=16; off=4.5;
outer=33; plenum_r=25.5; plenum_v=12000;
plenum_h=plenum_v/(PI*plenum_r*plenum_r);
base_floor=26; cone_h=23; rod_r=29; rod_d=3.6;
socket_entry=10.60; socket_depth=20.0; taper=1/20.047;
gasket=0.4; variant=0; eps=0.02;
function ctr(i)=[pitchr*cos(i*120),pitchr*sin(i*120)];
function neck(i,sgn)=ctr(i)+sgn*off*[-sin(i*120),cos(i*120)];
function mirrored(p)=[p[0],-p[1]];
module bolts(h){for(a=[60,180,300]) translate([rod_r*cos(a),rod_r*sin(a),-eps]) cylinder(d=rod_d,h=h+2*eps);}
module notch(h){translate([outer-0.8,-1.6,-eps]) cube([2,3.2,h+2*eps]);}
module receiver_neg(d=socket_entry, ht=base_floor){
    translate([0,0,-eps]) cylinder(d1=d,d2=d-socket_depth*taper,h=socket_depth+eps);
    translate([0,0,socket_depth-eps]) cylinder(d1=d-socket_depth*taper,d2=8.0,h=2+eps);
    translate([0,0,socket_depth+2-eps]) cylinder(d=8,h=ht-socket_depth-2+2*eps);
}
module base(){
    total=base_floor+plenum_h;
    difference(){
        union(){
            cylinder(r1=10.0,r2=outer,h=cone_h);
            translate([0,0,cone_h-eps]) cylinder(r=outer,h=total-cone_h+eps);
        }
        translate([0,0,base_floor]) cylinder(r=plenum_r,h=plenum_h+eps);
        receiver_neg(socket_entry,base_floor);
        bolts(total);
        // clearance for washer and M3 nut underneath; flat seating surface at z=23
        for(a=[60,180,300]) translate([rod_r*cos(a),rod_r*sin(a),-eps]) cylinder(d=7.2,h=cone_h+eps);
        // indexing notch only on wide top flange
        translate([outer-0.8,-1.6,cone_h-eps]) cube([2,3.2,total-cone_h+2*eps]);
    }
}
module multibore(){
    difference(){
        union(){
            for(i=[0:2]) translate(ctr(i)) cylinder(r=Ri[i]+2.6,h=H);
            // bolt columns and ribs, outside the acoustic cavities
            for(a=[60,180,300]) {
                translate([rod_r*cos(a),rod_r*sin(a)]) cylinder(r=3.9,h=H);
                for(b=[a-60,a+60]) hull(){
                    translate([rod_r*cos(a),rod_r*sin(a)]) cylinder(r=3.9,h=H);
                    translate([pitchr*cos(b),pitchr*sin(b)]) cylinder(r=2.5,h=H);
                }
            }
            // distinctive edge tab; aligns all pieces
            translate([27.5,-3.2,0]) cube([5.5,6.4,H]);
        }
        for(i=[0:2]) translate([ctr(i)[0],ctr(i)[1],-eps]) cylinder(r=Ri[i],h=H+2*eps);
        bolts(H); notch(H);
    }
}
module neckplate(isout=false,delta=0){
    D=isout?do_:di;
    L=isout?[for(l=Lo) max(plate,l+delta)]:Li;
    // mirror the outlet layout in print coordinates, so flipping about x aligns it.
    P=[for(i=[0:2]) isout?mirrored(neck(i,-1)):neck(i,1)];
    difference(){
        union(){
            cylinder(r=outer,h=plate);
            for(i=[0:2]) if(L[i]>plate) translate([P[i][0],P[i][1],plate-eps]) cylinder(r=D[i]/2+wall,h=L[i]-plate+eps);
        }
        for(i=[0:2]) translate([P[i][0],P[i][1],-eps]) cylinder(d=D[i],h=L[i]+2*eps);
        bolts(plate); notch(plate);
    }
}
module gauge(){
    // 3 samples: entry 10.4, 10.6, 10.8 mm. Print on same surface as base.
    for(i=[0:2]) translate([i*23,0,0]) difference(){
        union(){
            cylinder(d=20,h=23);
        }
        receiver_neg(10.4+i*.2,23.6);
        // notches 1,2,3 identify holes without relying on text
        for(j=[0:i]) rotate([0,0,25*j]) translate([9.4,-.7,0]) cube([2,1.4,4]);
    }
}
module gasket3(){
    difference(){
        cylinder(r=outer,h=.5);
        for(i=[0:2]) translate([ctr(i)[0],ctr(i)[1],-eps]) cylinder(r=Ri[i]+.1,h=.5+2*eps);
        bolts(.5);notch(.5);
    }
}
module gasketp(){
    difference(){
        cylinder(r=outer,h=.5);
        translate([0,0,-eps]) cylinder(r=plenum_r+.15,h=.5+2*eps);
        bolts(.5);notch(.5);
    }
}
module assembly(explode=0){
    z0=base_floor+plenum_h;
    z1=z0+gasket+explode;
    z2=z1+plate+gasket+explode;
    z3=z2+H+gasket+explode;
    color("#345d70") base();
    color("#d9b24c") translate([0,0,z1-gasket]) gasketp();
    color("#81b4aa") translate([0,0,z1]) neckplate();
    color("#d9b24c") translate([0,0,z2-gasket]) gasket3();
    color("#426d81",.7) translate([0,0,z2]) multibore();
    color("#d9b24c") translate([0,0,z3-gasket]) gasket3();
    color("#81b4aa") translate([0,0,z3+plate]) rotate([180,0,0]) neckplate(true);
}
if(part=="base")base();
else if(part=="body")multibore();
else if(part=="inlet")neckplate();
else if(part=="outlet")neckplate(true,variant);
else if(part=="fit_gauge")gauge();
else if(part=="gasket_3")gasket3();
else if(part=="gasket_plenum")gasketp();
else if(part=="exploded")assembly(16);
else if(part=="cutaway")difference(){assembly(); translate([0,-40,-1]) cube([40,80,150]);}
else assembly();
