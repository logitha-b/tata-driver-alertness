import requests
import json
import logging
import math

logger = logging.getLogger("EdgeGuard.OSMLocator")

class OSMLocator:
    """
    Finds the nearest hospitals and fire stations using the free OpenStreetMap Overpass API.
    Implements local mock fallbacks for offline stability and robust hackathon demonstration.
    """
    def __init__(self):
        # Default fallback coordinate is Hinjawadi, Pune (near Tata Technologies offices)
        self.default_lat = 18.5913
        self.default_lon = 73.7389
        
        # Local fallback data near Hinjawadi, Pune
        self.fallback_hospitals = [
            {
                "name": "Ruby Hall Clinic, Hinjawadi",
                "lat": 18.5956, "lon": 73.7431,
                "address": "Rajiv Gandhi Infotech Park, Phase 1, Hinjawadi, Pune",
                "phone": "+91 20 6699 9000",
                "distance_km": 0.0
            },
            {
                "name": "Lifepoint Multispecialty Hospital",
                "lat": 18.5985, "lon": 73.7681,
                "address": "Sayaji Hotel Road, Wakad, Pune",
                "phone": "+91 20 6718 6718",
                "distance_km": 0.0
            },
            {
                "name": "Hinjawadi Hospital & ICU",
                "lat": 18.5901, "lon": 73.7335,
                "address": "Hinjawadi Main Rd, Phase 1, Hinjawadi, Pune",
                "phone": "+91 98220 54101",
                "distance_km": 0.0
            }
        ]
        
        self.fallback_fire_stations = [
            {
                "name": "Hinjawadi Fire Station",
                "lat": 18.5878, "lon": 73.7362,
                "address": "Phase 1, Hinjawadi, Pune",
                "phone": "+91 20 2742 3333",
                "distance_km": 0.0
            },
            {
                "name": "Wakad Fire Station",
                "lat": 18.6012, "lon": 73.7654,
                "address": "Dutta Mandir Road, Wakad, Pune",
                "phone": "+91 20 2727 6101",
                "distance_km": 0.0
            }
        ]

    def haversine_distance(self, lat1, lon1, lat2, lon2):
        """Calculates distance between two lat/lon points in kilometers."""
        R = 6371.0 # Earth's radius in km
        
        d_lat = math.radians(lat2 - lat1)
        d_lon = math.radians(lon2 - lon1)
        
        a = math.sin(d_lat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2)**2
        c = 2 * math.asin(math.sqrt(a))
        
        return R * c

    def get_nearby_facilities(self, lat=None, lon=None, radius_meters=5000, db_manager=None):
        """
        Fetches nearest 3 hospitals and 2 fire stations.
        If coordinates are omitted, defaults to Hinjawadi, Pune.
        Queries Google Places if an API key is available, else falls back to OpenStreetMap Overpass.
        """
        if lat is None or lon is None:
            lat = self.default_lat
            lon = self.default_lon
            
        logger.info(f"Querying nearby facilities for GPS: {lat:.5f}, {lon:.5f}")
        
        # Check if Google Maps API Key is configured
        api_key = ""
        if db_manager is not None:
            api_key = db_manager.get_setting("google_maps_api_key", "")
            
        if not api_key:
            import os
            api_key = os.environ.get("GOOGLE_MAPS_API_KEY", "")
            
        if api_key:
            logger.info("Google Maps API Key found. Performing Google Places search...")
            google_results = self._get_nearby_google_places(lat, lon, radius_meters, api_key)
            if google_results:
                return google_results
            logger.warning("Google Places search returned no results or failed. Falling back to OpenStreetMap...")

        try:
            # Overpass QL query targeting hospitals and fire stations
            overpass_url = "https://overpass-api.de/api/interpreter"
            query = f"""
            [out:json][timeout:8];
            (
              node["amenity"="hospital"](around:{radius_meters},{lat},{lon});
              way["amenity"="hospital"](around:{radius_meters},{lat},{lon});
              node["amenity"="fire_station"](around:{radius_meters},{lat},{lon});
              way["amenity"="fire_station"](around:{radius_meters},{lat},{lon});
            );
            out center;
            """
            
            response = requests.post(overpass_url, data={"data": query}, headers={"User-Agent": "EdgeGuardDriverSafety/1.0"})
            
            if response.status_code == 200:
                data = response.json()
                hospitals = []
                fire_stations = []
                
                for element in data.get("elements", []):
                    # Get center if way, else standard coordinates
                    e_lat = element.get("lat") or element.get("center", {}).get("lat")
                    e_lon = element.get("lon") or element.get("center", {}).get("lon")
                    
                    if e_lat is None or e_lon is None:
                        continue
                        
                    dist = self.haversine_distance(lat, lon, e_lat, e_lon)
                    tags = element.get("tags", {})
                    name = tags.get("name") or tags.get("operator") or f"Unnamed {element['tags'].get('amenity', 'Facility')}"
                    address = tags.get("addr:street", "")
                    if tags.get("addr:housenumber"):
                        address = f"{tags.get('addr:housenumber')} {address}"
                    if not address:
                        address = "Address unavailable on OSM"
                    phone = tags.get("phone") or tags.get("contact:phone") or "Emergency line (108/101)"
                    
                    facility = {
                        "name": name,
                        "lat": e_lat,
                        "lon": e_lon,
                        "address": address,
                        "phone": phone,
                        "distance_km": round(dist, 2)
                    }
                    
                    if tags.get("amenity") == "hospital":
                        hospitals.append(facility)
                    elif tags.get("amenity") == "fire_station":
                        fire_stations.append(facility)
                
                # Sort by distance
                hospitals.sort(key=lambda x: x["distance_km"])
                fire_stations.sort(key=lambda x: x["distance_km"])
                
                # Cap sizes
                hospitals = hospitals[:3]
                fire_stations = fire_stations[:2]
                
                # If we got results from OSM, return them
                if hospitals or fire_stations:
                    logger.info(f"OSM locator successfully returned {len(hospitals)} hospitals and {len(fire_stations)} fire stations.")
                    return {
                        "hospitals": hospitals,
                        "fire_stations": fire_stations,
                        "source": "OpenStreetMap API"
                    }
            
            logger.warning(f"OSM returned status {response.status_code} or empty results. Falling back to local database...")
            
        except Exception as e:
            logger.error(f"Error querying OpenStreetMap Overpass API: {e}. Using local fallback data...")
            
        # Local fallback processing (re-calculate distances based on current coordinates)
        fallback_h = []
        for h in self.fallback_hospitals:
            h_copy = h.copy()
            h_copy["distance_km"] = round(self.haversine_distance(lat, lon, h["lat"], h["lon"]), 2)
            fallback_h.append(h_copy)
            
        fallback_f = []
        for f in self.fallback_fire_stations:
            f_copy = f.copy()
            f_copy["distance_km"] = round(self.haversine_distance(lat, lon, f["lat"], f["lon"]), 2)
            fallback_f.append(f_copy)
            
        fallback_h.sort(key=lambda x: x["distance_km"])
        fallback_f.sort(key=lambda x: x["distance_km"])
        
        return {
            "hospitals": fallback_h,
            "fire_stations": fallback_f,
            "source": "Local Seeding (Pune Fallback)"
        }

    def _get_nearby_google_places(self, lat, lon, radius, api_key):
        """Helper method to query Google Places API for hospitals and fire stations."""
        try:
            hospitals = []
            fire_stations = []
            
            types_map = {
                "hospital": (hospitals, 3),
                "fire_station": (fire_stations, 2)
            }
            
            for place_type, (list_to_populate, cap_limit) in types_map.items():
                url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
                params = {
                    "location": f"{lat},{lon}",
                    "radius": radius,
                    "type": place_type,
                    "key": api_key
                }
                response = requests.get(url, params=params)
                if response.status_code == 200:
                    data = response.json()
                    results = data.get("results", [])
                    
                    # Fetch detailed information (phone numbers) for top candidates
                    for place in results[:cap_limit]:
                        name = place.get("name", f"Unnamed {place_type.replace('_', ' ').title()}")
                        geom = place.get("geometry", {})
                        loc = geom.get("location", {})
                        e_lat = loc.get("lat")
                        e_lon = loc.get("lng")
                        address = place.get("vicinity", "Address unavailable")
                        place_id = place.get("place_id")
                        
                        if e_lat is None or e_lon is None:
                            continue
                            
                        dist = self.haversine_distance(lat, lon, e_lat, e_lon)
                        
                        # Query Place Details for phone number
                        phone = "Emergency line"
                        if place_id:
                            details_url = "https://maps.googleapis.com/maps/api/place/details/json"
                            details_params = {
                                "place_id": place_id,
                                "fields": "formatted_phone_number",
                                "key": api_key
                            }
                            details_response = requests.get(details_url, params=details_params)
                            if details_response.status_code == 200:
                                details_data = details_response.json()
                                details_result = details_data.get("result", {})
                                phone = details_result.get("formatted_phone_number") or phone
                                
                        facility = {
                            "name": name,
                            "lat": e_lat,
                            "lon": e_lon,
                            "address": address,
                            "phone": phone,
                            "distance_km": round(dist, 2)
                        }
                        list_to_populate.append(facility)
                        
            if hospitals or fire_stations:
                logger.info(f"Google Places API successfully returned {len(hospitals)} hospitals and {len(fire_stations)} fire stations.")
                return {
                    "hospitals": hospitals,
                    "fire_stations": fire_stations,
                    "source": "Google Places API"
                }
        except Exception as e:
            logger.error(f"Error querying Google Places API: {e}")
        return None

if __name__ == "__main__":
    locator = OSMLocator()
    results = locator.get_nearby_facilities()
    print(json.dumps(results, indent=2))
